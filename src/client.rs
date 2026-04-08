//! Client mode — attach to a running daemon and relay terminal I/O.
//!
//! The client:
//! 1. Connects to the daemon's Unix socket
//! 2. Sends a HELLO with the current terminal size
//! 3. Sets up the real terminal (raw mode, mouse capture, keyboard flags)
//! 4. Relay loop: stdin → daemon, daemon → stdout
//! 5. On exit, restores terminal and sends DETACH

use std::io::{self, Read, Write};
use std::os::unix::net::UnixStream;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use crossterm::event::{
    DisableBracketedPaste, DisableMouseCapture, EnableBracketedPaste, EnableMouseCapture,
    KeyboardEnhancementFlags, PopKeyboardEnhancementFlags, PushKeyboardEnhancementFlags,
};
use crossterm::{execute, terminal};
use tracing::info;

use crate::daemon;

/// Attach to a running daemon, relay terminal I/O, and block until detach.
pub fn attach() -> io::Result<()> {
    let path = daemon::daemon_socket_path();
    let mut stream = UnixStream::connect(&path).map_err(|e| {
        io::Error::new(
            e.kind(),
            format!("failed to connect to daemon at {}: {e}", path.display()),
        )
    })?;

    // Get terminal size
    let (cols, rows) = terminal::size()?;

    // Send HELLO with terminal size
    let mut hello_payload = Vec::with_capacity(4);
    hello_payload.extend_from_slice(&cols.to_be_bytes());
    hello_payload.extend_from_slice(&rows.to_be_bytes());
    daemon::write_message(&mut stream, daemon::MSG_HELLO, &hello_payload)?;

    // Set up terminal
    terminal::enable_raw_mode()?;
    execute!(
        io::stdout(),
        EnableMouseCapture,
        EnableBracketedPaste,
        PushKeyboardEnhancementFlags(
            KeyboardEnhancementFlags::DISAMBIGUATE_ESCAPE_CODES
                | KeyboardEnhancementFlags::REPORT_EVENT_TYPES
                | KeyboardEnhancementFlags::REPORT_ALTERNATE_KEYS
        )
    )?;

    // tmux modifyOtherKeys compatibility
    let in_tmux = std::env::var("TMUX").is_ok();
    if in_tmux {
        io::stdout().write_all(b"\x1b[>4;2m")?;
        io::stdout().flush()?;
    }

    let running = Arc::new(AtomicBool::new(true));

    // Clone stream for the writer side
    let mut write_stream = stream.try_clone()?;
    let mut read_stream = stream;

    // --- Thread 1: daemon → stdout (render output) ---
    let running_render = running.clone();
    let render_thread = std::thread::spawn(move || {
        let mut stdout = io::stdout();
        let mut buf = [0u8; 8192];
        loop {
            if !running_render.load(Ordering::Relaxed) {
                break;
            }
            match read_stream.read(&mut buf) {
                Ok(0) => {
                    info!("daemon closed connection");
                    running_render.store(false, Ordering::Relaxed);
                    break;
                }
                Ok(n) => {
                    if stdout.write_all(&buf[..n]).is_err() {
                        break;
                    }
                    let _ = stdout.flush();
                }
                Err(ref e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(_) => {
                    running_render.store(false, Ordering::Relaxed);
                    break;
                }
            }
        }
    });

    // --- Thread 2: stdin → daemon (input relay) ---
    let running_input = running.clone();
    let _input_thread = std::thread::spawn(move || {
        let stdin = io::stdin();
        let mut reader = stdin.lock();
        let mut buf = [0u8; 1024];
        let mut last_size = terminal::size().unwrap_or((80, 24));

        loop {
            if !running_input.load(Ordering::Relaxed) {
                break;
            }

            // Check for terminal resize
            if let Ok(new_size) = terminal::size() {
                if new_size != last_size {
                    last_size = new_size;
                    let mut resize_payload = Vec::with_capacity(4);
                    resize_payload.extend_from_slice(&new_size.0.to_be_bytes());
                    resize_payload.extend_from_slice(&new_size.1.to_be_bytes());
                    if daemon::write_message(
                        &mut write_stream,
                        daemon::MSG_RESIZE,
                        &resize_payload,
                    )
                    .is_err()
                    {
                        running_input.store(false, Ordering::Relaxed);
                        break;
                    }
                }
            }

            match reader.read(&mut buf) {
                Ok(0) => {
                    // EOF on stdin (rare but possible)
                    running_input.store(false, Ordering::Relaxed);
                    break;
                }
                Ok(n) => {
                    if daemon::write_message(
                        &mut write_stream,
                        daemon::MSG_INPUT,
                        &buf[..n],
                    )
                    .is_err()
                    {
                        running_input.store(false, Ordering::Relaxed);
                        break;
                    }
                }
                Err(ref e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(_) => {
                    running_input.store(false, Ordering::Relaxed);
                    break;
                }
            }
        }

        // Send DETACH on clean exit
        let _ = daemon::write_message(&mut write_stream, daemon::MSG_DETACH, &[]);
    });

    // Wait for either thread to finish
    let _ = render_thread.join();
    running.store(false, Ordering::Relaxed);
    // The input thread may be blocked on stdin read; it will eventually unblock

    // Restore terminal
    if in_tmux {
        io::stdout().write_all(b"\x1b[>4;0m")?;
        io::stdout().flush()?;
    }
    execute!(
        io::stdout(),
        PopKeyboardEnhancementFlags,
        DisableBracketedPaste,
        DisableMouseCapture
    )?;
    terminal::disable_raw_mode()?;

    // Clear screen and reset cursor
    execute!(
        io::stdout(),
        crossterm::terminal::Clear(crossterm::terminal::ClearType::All),
        crossterm::cursor::MoveTo(0, 0)
    )?;

    if running.load(Ordering::Relaxed) {
        println!("detached from herdr daemon");
    } else {
        println!("herdr daemon exited");
    }

    Ok(())
}
