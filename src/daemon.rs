//! Daemon mode — headless server that survives SSH disconnects.
//!
//! When herdr runs as a daemon, it holds all PTYs and child processes in the
//! background.  A thin client (`herdr attach`) connects over a Unix socket to
//! relay terminal I/O.  If the client disconnects (e.g. SSH dies), the daemon
//! keeps running and a new client can re-attach.
//!
//! ## Protocol (client ↔ daemon over Unix socket)
//!
//! **Client → Daemon** (framed messages):
//!
//! ```text
//! [1 byte type][4 bytes payload length BE][payload]
//! Type 0x01 HELLO   — initial handshake: [u16 cols][u16 rows]
//! Type 0x02 INPUT   — raw terminal input bytes
//! Type 0x03 RESIZE  — [u16 cols][u16 rows]
//! Type 0x04 DETACH  — graceful detach (no payload)
//! ```
//!
//! **Daemon → Client**: raw ANSI bytes produced by the ratatui CrosstermBackend
//! (no framing — the client writes them straight to stdout).

use std::io::{self, BufWriter, Read, Write};
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use crossterm::cursor::{Hide, MoveTo, Show};
use crossterm::style::{
    Color as CrosstermColor, Colors as CrosstermColors, Print, SetAttribute, SetBackgroundColor,
    SetColors, SetForegroundColor,
};
use crossterm::terminal::Clear;
use crossterm::{execute, queue};
use ratatui::backend::{Backend, ClearType, WindowSize};
use ratatui::buffer::Cell;
use ratatui::layout::{Position, Size};
use ratatui::style::{Color, Modifier};
use ratatui::backend::IntoCrossterm;
use tracing::{debug, error, info, warn};

// ---------------------------------------------------------------------------
// Protocol message types
// ---------------------------------------------------------------------------

pub const MSG_HELLO: u8 = 0x01;
pub const MSG_INPUT: u8 = 0x02;
pub const MSG_RESIZE: u8 = 0x03;
pub const MSG_DETACH: u8 = 0x04;

/// Read a framed message from the client connection.
/// Returns `(type, payload)`.  Returns `None` on EOF / error.
pub fn read_client_message(stream: &mut UnixStream) -> Option<(u8, Vec<u8>)> {
    let mut header = [0u8; 5];
    if read_exact_or_eof(stream, &mut header).ok()? == 0 {
        return None;
    }
    let msg_type = header[0];
    let len = u32::from_be_bytes([header[1], header[2], header[3], header[4]]) as usize;
    if len == 0 {
        return Some((msg_type, Vec::new()));
    }
    let mut payload = vec![0u8; len];
    if read_exact_or_eof(stream, &mut payload).ok()? == 0 {
        return None;
    }
    Some((msg_type, payload))
}

/// Write a framed message to the daemon.
pub fn write_message(stream: &mut impl Write, msg_type: u8, payload: &[u8]) -> io::Result<()> {
    let len = payload.len() as u32;
    let header = [
        msg_type,
        (len >> 24) as u8,
        (len >> 16) as u8,
        (len >> 8) as u8,
        len as u8,
    ];
    stream.write_all(&header)?;
    if !payload.is_empty() {
        stream.write_all(payload)?;
    }
    stream.flush()
}

fn read_exact_or_eof(stream: &mut impl Read, buf: &mut [u8]) -> io::Result<usize> {
    let mut total = 0;
    while total < buf.len() {
        match stream.read(&mut buf[total..]) {
            Ok(0) => return Ok(0),
            Ok(n) => total += n,
            Err(ref e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        }
    }
    Ok(total)
}

// ---------------------------------------------------------------------------
// Daemon socket path
// ---------------------------------------------------------------------------

pub fn daemon_socket_path() -> PathBuf {
    if let Ok(dir) = std::env::var("XDG_RUNTIME_DIR") {
        return PathBuf::from(dir).join("herdr-daemon.sock");
    }
    crate::config::config_dir().join("herdr-daemon.sock")
}

/// Returns true if a daemon is already running (socket exists and is responsive).
pub fn daemon_is_running() -> bool {
    let path = daemon_socket_path();
    if !path.exists() {
        return false;
    }
    UnixStream::connect(&path).is_ok()
}

// ---------------------------------------------------------------------------
// SharedWriter — directs output to the connected client or /dev/null
// ---------------------------------------------------------------------------

#[derive(Clone)]
pub struct SharedWriter {
    inner: Arc<Mutex<Option<BufWriter<UnixStream>>>>,
}

impl SharedWriter {
    pub fn new() -> Self {
        Self {
            inner: Arc::new(Mutex::new(None)),
        }
    }

    pub fn set_client(&self, stream: UnixStream) {
        if let Ok(mut guard) = self.inner.lock() {
            *guard = Some(BufWriter::new(stream));
        }
    }

    pub fn clear_client(&self) {
        if let Ok(mut guard) = self.inner.lock() {
            *guard = None;
        }
    }

    #[allow(dead_code)]
    pub fn has_client(&self) -> bool {
        self.inner
            .lock()
            .map(|g| g.is_some())
            .unwrap_or(false)
    }
}

impl Write for SharedWriter {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        if let Ok(mut guard) = self.inner.lock() {
            if let Some(ref mut stream) = *guard {
                match stream.write(buf) {
                    Ok(n) => return Ok(n),
                    Err(e) => {
                        // Client disconnected — drop it
                        warn!("client write error, detaching: {e}");
                        *guard = None;
                        return Ok(buf.len()); // swallow
                    }
                }
            }
        }
        // No client — discard silently
        Ok(buf.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        if let Ok(mut guard) = self.inner.lock() {
            if let Some(ref mut stream) = *guard {
                if let Err(e) = stream.flush() {
                    warn!("client flush error, detaching: {e}");
                    *guard = None;
                }
            }
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// DaemonBackend — ratatui Backend with configurable size and shared writer
// ---------------------------------------------------------------------------

/// Custom ratatui Backend that renders to a connected client socket.
/// When no client is connected, output is silently discarded.
pub struct DaemonBackend {
    writer: SharedWriter,
    size: Arc<Mutex<(u16, u16)>>, // (width, height) = (cols, rows)
    cursor: Position,
}

impl DaemonBackend {
    pub fn new(writer: SharedWriter, size: Arc<Mutex<(u16, u16)>>) -> Self {
        Self {
            writer,
            size,
            cursor: Position::default(),
        }
    }

    #[allow(dead_code)]
    pub fn set_size(&self, cols: u16, rows: u16) {
        if let Ok(mut s) = self.size.lock() {
            *s = (cols, rows);
        }
    }
}

impl Backend for DaemonBackend {
    type Error = io::Error;

    fn draw<'a, I>(&mut self, content: I) -> io::Result<()>
    where
        I: Iterator<Item = (u16, u16, &'a Cell)>,
    {
        let mut fg = Color::Reset;
        let mut bg = Color::Reset;
        let mut modifier = Modifier::empty();
        let mut last_pos: Option<Position> = None;
        for (x, y, cell) in content {
            if !matches!(last_pos, Some(p) if x == p.x + 1 && y == p.y) {
                queue!(self.writer, MoveTo(x, y))?;
            }
            last_pos = Some(Position { x, y });
            if cell.modifier != modifier {
                let diff = ModifierDiff {
                    from: modifier,
                    to: cell.modifier,
                };
                diff.queue(&mut self.writer)?;
                modifier = cell.modifier;
            }
            if cell.fg != fg || cell.bg != bg {
                queue!(
                    self.writer,
                    SetColors(CrosstermColors::new(
                        cell.fg.into_crossterm(),
                        cell.bg.into_crossterm(),
                    ))
                )?;
                fg = cell.fg;
                bg = cell.bg;
            }
            queue!(self.writer, Print(cell.symbol()))?;
        }
        queue!(
            self.writer,
            SetForegroundColor(CrosstermColor::Reset),
            SetBackgroundColor(CrosstermColor::Reset),
            SetAttribute(crossterm::style::Attribute::Reset),
        )
    }

    fn hide_cursor(&mut self) -> io::Result<()> {
        execute!(self.writer, Hide)
    }

    fn show_cursor(&mut self) -> io::Result<()> {
        execute!(self.writer, Show)
    }

    fn get_cursor_position(&mut self) -> io::Result<Position> {
        Ok(self.cursor)
    }

    fn set_cursor_position<P: Into<Position>>(&mut self, position: P) -> io::Result<()> {
        self.cursor = position.into();
        execute!(self.writer, MoveTo(self.cursor.x, self.cursor.y))
    }

    fn clear(&mut self) -> io::Result<()> {
        self.clear_region(ClearType::All)
    }

    fn clear_region(&mut self, clear_type: ClearType) -> io::Result<()> {
        execute!(
            self.writer,
            Clear(match clear_type {
                ClearType::All => crossterm::terminal::ClearType::All,
                ClearType::AfterCursor => crossterm::terminal::ClearType::FromCursorDown,
                ClearType::BeforeCursor => crossterm::terminal::ClearType::FromCursorUp,
                ClearType::CurrentLine => crossterm::terminal::ClearType::CurrentLine,
                ClearType::UntilNewLine => crossterm::terminal::ClearType::UntilNewLine,
            })
        )
    }

    fn size(&self) -> io::Result<Size> {
        let (width, height) = self.size.lock().unwrap_or_else(|e| e.into_inner()).clone();
        Ok(Size { width, height })
    }

    fn window_size(&mut self) -> io::Result<WindowSize> {
        let s = self.size()?;
        Ok(WindowSize {
            columns_rows: s,
            pixels: Size {
                width: 0,
                height: 0,
            },
        })
    }

    fn flush(&mut self) -> io::Result<()> {
        self.writer.flush()
    }
}

// ---------------------------------------------------------------------------
// ModifierDiff — queues crossterm attribute changes (copied from ratatui-crossterm)
// ---------------------------------------------------------------------------

struct ModifierDiff {
    from: Modifier,
    to: Modifier,
}

impl ModifierDiff {
    fn queue<W: Write>(&self, mut w: W) -> io::Result<()> {
        use crossterm::style::Attribute;

        let removed = self.from - self.to;
        if removed.contains(Modifier::REVERSED) {
            queue!(w, SetAttribute(Attribute::NoReverse))?;
        }
        if removed.contains(Modifier::BOLD) {
            queue!(w, SetAttribute(Attribute::NormalIntensity))?;
            if self.to.contains(Modifier::DIM) {
                queue!(w, SetAttribute(Attribute::Dim))?;
            }
        }
        if removed.contains(Modifier::ITALIC) {
            queue!(w, SetAttribute(Attribute::NoItalic))?;
        }
        if removed.contains(Modifier::UNDERLINED) {
            queue!(w, SetAttribute(Attribute::NoUnderline))?;
        }
        if removed.contains(Modifier::DIM) {
            queue!(w, SetAttribute(Attribute::NormalIntensity))?;
        }
        if removed.contains(Modifier::CROSSED_OUT) {
            queue!(w, SetAttribute(Attribute::NotCrossedOut))?;
        }
        if removed.contains(Modifier::SLOW_BLINK) || removed.contains(Modifier::RAPID_BLINK) {
            queue!(w, SetAttribute(Attribute::NoBlink))?;
        }
        if removed.contains(Modifier::HIDDEN) {
            queue!(w, SetAttribute(Attribute::NoHidden))?;
        }

        let added = self.to - self.from;
        if added.contains(Modifier::REVERSED) {
            queue!(w, SetAttribute(Attribute::Reverse))?;
        }
        if added.contains(Modifier::BOLD) {
            queue!(w, SetAttribute(Attribute::Bold))?;
        }
        if added.contains(Modifier::ITALIC) {
            queue!(w, SetAttribute(Attribute::Italic))?;
        }
        if added.contains(Modifier::UNDERLINED) {
            queue!(w, SetAttribute(Attribute::Underlined))?;
        }
        if added.contains(Modifier::DIM) {
            queue!(w, SetAttribute(Attribute::Dim))?;
        }
        if added.contains(Modifier::CROSSED_OUT) {
            queue!(w, SetAttribute(Attribute::CrossedOut))?;
        }
        if added.contains(Modifier::SLOW_BLINK) {
            queue!(w, SetAttribute(Attribute::SlowBlink))?;
        }
        if added.contains(Modifier::RAPID_BLINK) {
            queue!(w, SetAttribute(Attribute::RapidBlink))?;
        }
        if added.contains(Modifier::HIDDEN) {
            queue!(w, SetAttribute(Attribute::Hidden))?;
        }

        Ok(())
    }
}

// ---------------------------------------------------------------------------
// DaemonServer — listens for client attach connections
// ---------------------------------------------------------------------------

pub struct DaemonServer {
    #[allow(dead_code)]
    pub writer: SharedWriter,
    #[allow(dead_code)]
    pub terminal_size: Arc<Mutex<(u16, u16)>>,
    #[allow(dead_code)]
    pub input_tx: tokio::sync::mpsc::Sender<crate::raw_input::RawInputEvent>,
    running: Arc<AtomicBool>,
    _listener_thread: std::thread::JoinHandle<()>,
    path: PathBuf,
    #[allow(dead_code)]
    render_notify: Arc<tokio::sync::Notify>,
    #[allow(dead_code)]
    render_dirty: Arc<AtomicBool>,
}

impl Drop for DaemonServer {
    fn drop(&mut self) {
        self.running.store(false, Ordering::Relaxed);
        let _ = std::fs::remove_file(&self.path);
    }
}

impl DaemonServer {
    pub fn start(
        writer: SharedWriter,
        terminal_size: Arc<Mutex<(u16, u16)>>,
        input_tx: tokio::sync::mpsc::Sender<crate::raw_input::RawInputEvent>,
        render_notify: Arc<tokio::sync::Notify>,
        render_dirty: Arc<AtomicBool>,
    ) -> io::Result<Self> {
        let path = daemon_socket_path();
        // Clean up stale socket
        if path.exists() {
            if UnixStream::connect(&path).is_ok() {
                return Err(io::Error::new(
                    io::ErrorKind::AddrInUse,
                    "daemon is already running",
                ));
            }
            let _ = std::fs::remove_file(&path);
        }
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }

        let listener = UnixListener::bind(&path)?;
        // Restrict permissions
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mut perms = std::fs::metadata(&path)?.permissions();
            perms.set_mode(0o600);
            std::fs::set_permissions(&path, perms)?;
        }
        info!(path = %path.display(), "daemon server listening for clients");

        let running = Arc::new(AtomicBool::new(true));
        let listener_running = running.clone();
        let listener_writer = writer.clone();
        let listener_size = terminal_size.clone();
        let listener_input_tx = input_tx.clone();
        let listener_path = path.clone();
        let listener_render_notify = render_notify.clone();
        let listener_render_dirty = render_dirty.clone();

        let thread = std::thread::spawn(move || {
            listener
                .set_nonblocking(false)
                .expect("set_nonblocking failed");

            loop {
                if !listener_running.load(Ordering::Relaxed) {
                    break;
                }
                match listener.accept() {
                    Ok((stream, _addr)) => {
                        info!("client connected");
                        // Only one client at a time — disconnect previous
                        listener_writer.clear_client();
                        handle_client_connection(
                            stream,
                            listener_writer.clone(),
                            listener_size.clone(),
                            listener_input_tx.clone(),
                            listener_running.clone(),
                            listener_render_notify.clone(),
                            listener_render_dirty.clone(),
                        );
                    }
                    Err(e) => {
                        if !listener_running.load(Ordering::Relaxed) {
                            break;
                        }
                        error!("daemon accept error: {e}");
                        std::thread::sleep(std::time::Duration::from_millis(100));
                    }
                }
            }
            debug!("daemon listener thread exiting");
            let _ = std::fs::remove_file(&listener_path);
        });

        Ok(Self {
            writer,
            terminal_size,
            input_tx,
            running,
            _listener_thread: thread,
            render_notify,
            render_dirty,
            path,
        })
    }
}

fn handle_client_connection(
    stream: UnixStream,
    writer: SharedWriter,
    terminal_size: Arc<Mutex<(u16, u16)>>,
    input_tx: tokio::sync::mpsc::Sender<crate::raw_input::RawInputEvent>,
    running: Arc<AtomicBool>,
    render_notify: Arc<tokio::sync::Notify>,
    render_dirty: Arc<AtomicBool>,
) {
    // Clone the stream — one copy for reading (this thread), one for writing (shared)
    let write_stream = match stream.try_clone() {
        Ok(s) => s,
        Err(e) => {
            error!("failed to clone client stream: {e}");
            return;
        }
    };
    let mut read_stream = stream;

    // Spawn a thread to read client messages
    std::thread::spawn(move || {
        // Wait for HELLO
        let Some((msg_type, payload)) = read_client_message(&mut read_stream) else {
            warn!("client disconnected before HELLO");
            return;
        };
        if msg_type != MSG_HELLO || payload.len() < 4 {
            warn!("expected HELLO, got type={msg_type}");
            return;
        }
        let cols = u16::from_be_bytes([payload[0], payload[1]]);
        let rows = u16::from_be_bytes([payload[2], payload[3]]);
        info!(cols, rows, "client attached");

        // Update terminal size
        if let Ok(mut size) = terminal_size.lock() {
            *size = (cols, rows);
        }

        // Set up the output writer
        writer.set_client(write_stream);

        // Force a full re-render for the new client
        render_dirty.store(true, Ordering::Release);
        render_notify.notify_one();

        // Read input messages until disconnect
        loop {
            if !running.load(Ordering::Relaxed) {
                break;
            }
            let Some((msg_type, payload)) = read_client_message(&mut read_stream) else {
                info!("client disconnected");
                writer.clear_client();
                break;
            };
            match msg_type {
                MSG_INPUT => {
                    // Parse raw terminal input bytes into events and forward
                    forward_raw_input(&payload, &input_tx);
                }
                MSG_RESIZE => {
                    if payload.len() >= 4 {
                        let cols = u16::from_be_bytes([payload[0], payload[1]]);
                        let rows = u16::from_be_bytes([payload[2], payload[3]]);
                        debug!(cols, rows, "client resize");
                        if let Ok(mut size) = terminal_size.lock() {
                            *size = (cols, rows);
                        }
                        // Signal re-render with the new size
                        render_dirty.store(true, Ordering::Release);
                        render_notify.notify_one();
                    }
                }
                MSG_DETACH => {
                    info!("client requested detach");
                    writer.clear_client();
                    break;
                }
                _ => {
                    warn!("unknown client message type: {msg_type}");
                }
            }
        }
    });
}

/// Parse raw terminal input bytes and send them as RawInputEvents.
fn forward_raw_input(
    bytes: &[u8],
    tx: &tokio::sync::mpsc::Sender<crate::raw_input::RawInputEvent>,
) {
    // We use the same extraction logic as raw_input, but inline it here
    // since we're processing complete chunks from the client.
    let mut buffer = bytes.to_vec();
    loop {
        let Some((event, consumed)) = crate::raw_input::extract_one_event(&buffer) else {
            break;
        };
        let _ = tx.blocking_send(event);
        buffer.drain(..consumed);
    }
    // Flush any remaining bytes as incomplete
    if !buffer.is_empty() {
        crate::raw_input::flush_incomplete_buffer(&mut buffer, tx);
    }
}

// ---------------------------------------------------------------------------
// Daemonize — fork to background
// ---------------------------------------------------------------------------

/// Forks the current process into a background daemon.
/// Returns `Ok(true)` in the daemon child, `Ok(false)` in the parent.
pub fn daemonize() -> io::Result<bool> {
    unsafe {
        // First fork
        let pid = libc::fork();
        if pid < 0 {
            return Err(io::Error::last_os_error());
        }
        if pid > 0 {
            // Parent — wait briefly for daemon to start, then exit
            return Ok(false);
        }

        // Child — become session leader
        if libc::setsid() < 0 {
            return Err(io::Error::last_os_error());
        }

        // Second fork to prevent reacquiring a terminal
        let pid = libc::fork();
        if pid < 0 {
            return Err(io::Error::last_os_error());
        }
        if pid > 0 {
            // First child exits
            std::process::exit(0);
        }

        // Daemon (grandchild) — redirect stdio
        let devnull = libc::open(b"/dev/null\0".as_ptr() as *const _, libc::O_RDWR);
        if devnull >= 0 {
            libc::dup2(devnull, 0); // stdin
            libc::dup2(devnull, 1); // stdout
            libc::dup2(devnull, 2); // stderr
            if devnull > 2 {
                libc::close(devnull);
            }
        }
    }

    Ok(true)
}

/// Write the daemon PID to a file for management.
pub fn write_pid_file() -> io::Result<()> {
    let path = crate::config::config_dir().join("herdr-daemon.pid");
    std::fs::write(&path, format!("{}", std::process::id()))
}

/// Read the daemon PID from the pid file.
#[allow(dead_code)]
pub fn read_daemon_pid() -> Option<u32> {
    let path = crate::config::config_dir().join("herdr-daemon.pid");
    std::fs::read_to_string(&path)
        .ok()?
        .trim()
        .parse()
        .ok()
}

/// Clean up daemon files.
pub fn cleanup_daemon_files() {
    let _ = std::fs::remove_file(daemon_socket_path());
    let _ = std::fs::remove_file(crate::config::config_dir().join("herdr-daemon.pid"));
}
