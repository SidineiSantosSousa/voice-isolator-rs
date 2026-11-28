//! The tray icon, and what goes on while the window is hidden.
//!
//! A hidden window is not drawn, and the window's own code runs only when
//! it is drawn. So the tray lives on a thread of its own, with its own
//! message loop (`win::pump`): the icon and its menu are created there, a
//! click or a menu choice is acted on there, and a tick every quarter of a
//! second keeps the session's state moving (`Gui::tick`) and the icon, its
//! tooltip and the menu's marks up to date. Showing the window again is
//! done from here through Windows, not through the window's own loop.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use eframe::egui;
use global_hotkey::hotkey::HotKey;
use global_hotkey::{GlobalHotKeyEvent, GlobalHotKeyManager, HotKeyState};
use tray_icon::menu::{CheckMenuItem, Menu, MenuEvent, MenuItem, PredefinedMenuItem, Submenu};
use tray_icon::{Icon, MouseButton, MouseButtonState, TrayIconBuilder, TrayIconEvent};
use voice_isolator::engine::EngineKind;

use super::icon::{self, TrayState};
use super::options::{HotkeyAction, HotkeyError};
use super::{lock, log, model_name, notify, win, Gui, TrayView};

/// How often the state is looked at while nothing else happens.
const TICK: Duration = Duration::from_millis(250);

fn picture(state: TrayState) -> Option<Icon> {
    Icon::from_rgba(icon::rgba(state, 32), 32, 32).ok()
}

/// The menu of the tray icon; its texts follow the window's language.
struct Items {
    menu: Menu,
    open: MenuItem,
    toggle: MenuItem,
    mute: CheckMenuItem,
    model: Submenu,
    models: Vec<(EngineKind, CheckMenuItem)>,
    quit: MenuItem,
}

impl Items {
    fn new() -> Items {
        let items = Items {
            menu: Menu::new(),
            open: MenuItem::with_id("open", "", true, None),
            toggle: MenuItem::with_id("toggle", "", true, None),
            mute: CheckMenuItem::with_id("mute", "", true, false, None),
            model: Submenu::new("", true),
            models: EngineKind::ALL
                .into_iter()
                .map(|kind| {
                    let id = format!("model:{}", kind.name());
                    (
                        kind,
                        CheckMenuItem::with_id(id, model_name(kind), true, false, None),
                    )
                })
                .collect(),
            quit: MenuItem::with_id("quit", "", true, None),
        };
        for (_, item) in &items.models {
            let _ = items.model.append(item);
        }
        let _ = items.menu.append(&items.open);
        let _ = items.menu.append(&items.toggle);
        let _ = items.menu.append(&items.mute);
        let _ = items.menu.append(&items.model);
        let _ = items.menu.append(&PredefinedMenuItem::separator());
        let _ = items.menu.append(&items.quit);
        items
    }

    /// The texts and marks for what the tray shows now.
    fn apply(&self, view: &TrayView) {
        let tr = |pt: &'static str, en: &'static str| if view.portuguese { pt } else { en };
        self.open.set_text(tr("Abrir", "Open"));
        self.toggle.set_text(if view.busy {
            tr("Desligar", "Turn off")
        } else {
            tr("Ligar", "Turn on")
        });
        self.mute.set_text(tr("Silenciar", "Mute"));
        self.mute.set_checked(view.muted);
        self.model.set_text(tr("Modelo", "Model"));
        for (kind, item) in &self.models {
            item.set_checked(*kind == view.engine);
        }
        self.quit.set_text(tr("Sair", "Quit"));
    }
}

/// The global hotkeys in force. They are registered on this thread, whose
/// message loop is what delivers them.
struct Hotkeys {
    manager: Option<GlobalHotKeyManager>,
    /// The text each was registered from, and the key it gave.
    registered: [(String, Option<HotKey>); 3],
    /// The ids of the keys in force, for the handler to tell them apart.
    ids: Arc<Mutex<[Option<u32>; 3]>>,
}

impl Hotkeys {
    fn new() -> Hotkeys {
        Hotkeys {
            manager: GlobalHotKeyManager::new().ok(),
            registered: Default::default(),
            ids: Arc::default(),
        }
    }

    /// Makes the keys in force the ones `wanted` names. Returns why each
    /// is not, when anything changed.
    fn follow(&mut self, wanted: &[String; 3]) -> Option<[Option<HotkeyError>; 3]> {
        if wanted
            .iter()
            .zip(&self.registered)
            .all(|(text, (was, _))| text == was)
        {
            return None;
        }
        let mut errors = [None; 3];
        for (i, text) in wanted.iter().enumerate() {
            let (was, key) = &mut self.registered[i];
            if text != was {
                // the old key goes, whatever comes of the new one
                if let (Some(manager), Some(old)) = (&self.manager, key.take()) {
                    let _ = manager.unregister(old);
                }
                *was = text.clone();
                if !text.is_empty() {
                    match (text.parse::<HotKey>(), &self.manager) {
                        (Ok(new), Some(manager)) if manager.register(new).is_ok() => {
                            *key = Some(new)
                        }
                        (Ok(_), _) => errors[i] = Some(HotkeyError::Taken),
                        (Err(_), _) => errors[i] = Some(HotkeyError::Invalid),
                    }
                }
            } else if !text.is_empty() && key.is_none() {
                // unchanged and still not in force: the same reason as before
                errors[i] = Some(match text.parse::<HotKey>() {
                    Ok(_) => HotkeyError::Taken,
                    Err(_) => HotkeyError::Invalid,
                });
            }
        }
        let ids = [0, 1, 2].map(|i| self.registered[i].1.map(|key| key.id()));
        *self.ids.lock().unwrap_or_else(|e| e.into_inner()) = ids;
        Some(errors)
    }
}

/// The tray side of the program, running on its own thread.
pub struct Shell {
    window: isize,
    visible: Arc<AtomicBool>,
    /// Whether the icon is in the tray: without it the window is never hidden.
    alive: Arc<AtomicBool>,
    stop: Arc<AtomicBool>,
    thread: Option<std::thread::JoinHandle<()>>,
}

fn show(window: isize, visible: &AtomicBool, ctx: &egui::Context) {
    visible.store(true, Ordering::Relaxed);
    win::show_window(window);
    ctx.request_repaint();
}

impl Shell {
    /// Puts the icon in the tray. `window` is the window's handle, and
    /// `visible` what the rest of the program reads to know it is shown.
    pub fn start(
        core: Arc<Mutex<Gui>>,
        window: isize,
        ctx: egui::Context,
        visible: Arc<AtomicBool>,
        instance: Option<win::Instance>,
    ) -> Shell {
        let (alive, stop) = (Arc::new(AtomicBool::new(false)), Arc::default());
        let thread = {
            let (visible, alive, stop) = (visible.clone(), alive.clone(), Arc::clone(&stop));
            std::thread::spawn(move || run(core, window, ctx, visible, alive, stop, instance))
        };
        Shell {
            window,
            visible,
            alive,
            stop,
            thread: Some(thread),
        }
    }

    /// Whether the window can be hidden: the icon to bring it back is there.
    pub fn alive(&self) -> bool {
        self.alive.load(Ordering::Relaxed)
    }

    pub fn hide_window(&self) {
        self.visible.store(false, Ordering::Relaxed);
        win::hide_window(self.window);
    }

    /// Whether the window is shown (not hidden to the tray).
    pub fn window_shown(&self) -> bool {
        self.visible.load(Ordering::Relaxed)
    }

    /// Ends the tray's thread, which takes the icon away: the program is
    /// closing by its window.
    pub fn stop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

fn run(
    core: Arc<Mutex<Gui>>,
    window: isize,
    ctx: egui::Context,
    visible: Arc<AtomicBool>,
    alive: Arc<AtomicBool>,
    stop: Arc<AtomicBool>,
    instance: Option<win::Instance>,
) {
    let mut shown = lock(&core).tray_view();
    let items = Items::new();
    items.apply(&shown);
    let mut builder = TrayIconBuilder::new()
        .with_menu(Box::new(items.menu.clone()))
        .with_tooltip(&shown.tooltip)
        .with_menu_on_left_click(false);
    if let Some(icon) = picture(shown.state) {
        builder = builder.with_icon(icon);
    }
    let tray = match builder.build() {
        Ok(tray) => tray,
        Err(e) => {
            log::write(&format!("the tray icon could not be created: {e}"));
            return;
        }
    };
    alive.store(true, Ordering::Relaxed);
    let mut high_priority = false;

    // "Sair" was chosen: the session ends and the process with it, from the
    // loop below, once the menu has closed
    let quit = Arc::new(AtomicBool::new(false));
    // a menu choice may have moved a mark the state does not agree with
    let stale = Arc::new(AtomicBool::new(false));
    {
        let (core, ctx, visible, quit, stale) = (
            core.clone(),
            ctx.clone(),
            visible.clone(),
            quit.clone(),
            stale.clone(),
        );
        MenuEvent::set_event_handler(Some(Arc::new(move |event: MenuEvent| {
            match event.id.0.as_str() {
                "open" => show(window, &visible, &ctx),
                "quit" => quit.store(true, Ordering::Relaxed),
                choice => lock(&core).tray_action(choice),
            }
            stale.store(true, Ordering::Relaxed);
            ctx.request_repaint();
        })));
    }
    {
        let (ctx, visible) = (ctx.clone(), visible.clone());
        TrayIconEvent::set_event_handler(Some(move |event: TrayIconEvent| {
            if let TrayIconEvent::Click {
                button: MouseButton::Left,
                button_state: MouseButtonState::Up,
                ..
            } = event
            {
                show(window, &visible, &ctx);
            }
        }));
    }

    // a hotkey acts whatever program is in front, the window hidden or not
    let mut hotkeys = Hotkeys::new();
    {
        let (core, ctx, stale, ids) = (
            core.clone(),
            ctx.clone(),
            stale.clone(),
            hotkeys.ids.clone(),
        );
        GlobalHotKeyEvent::set_event_handler(Some(move |event: GlobalHotKeyEvent| {
            if event.state() == HotKeyState::Pressed {
                let which = ids
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .iter()
                    .position(|id| *id == Some(event.id()));
                if let Some(which) = which {
                    lock(&core).hotkey(HotkeyAction::ALL[which]);
                    stale.store(true, Ordering::Relaxed);
                    ctx.request_repaint();
                }
            }
        }));
    }

    win::pump(TICK, || {
        if stop.load(Ordering::Relaxed) {
            return false;
        }
        // the hotkeys follow the options, and the window is told which of
        // them Windows would not take
        let (wanted, high) = {
            let gui = lock(&core);
            (gui.options.hotkeys.clone(), gui.options.high_priority)
        };
        if let Some(errors) = hotkeys.follow(&wanted) {
            for (text, error) in wanted.iter().zip(&errors) {
                if let Some(error) = error {
                    log::write(&format!("hotkey {text:?} is not in force: {error:?}"));
                }
            }
            lock(&core).hotkey_errors = errors;
            ctx.request_repaint();
        }
        if high != high_priority {
            high_priority = high;
            win::set_high_priority(high);
            log::write(if high {
                "process priority: high"
            } else {
                "process priority: normal"
            });
        }
        // an installer about to replace the program, or a script, asked it
        // to close: the same way out as "Sair"
        if voice_isolator::winmic::close_asked() {
            log::write("asked to close by Windows, an installer or a script");
            quit.store(true, Ordering::Relaxed);
        }
        if instance.as_ref().is_some_and(|i| i.quit_asked()) {
            log::write("asked to leave by another copy (--quit)");
            quit.store(true, Ordering::Relaxed);
        }
        // another copy of the program was started: it asked for the window
        if instance.as_ref().is_some_and(|i| i.signalled()) {
            show(window, &visible, &ctx);
        }
        if quit.load(Ordering::Relaxed) {
            // ends the session and waits: the microphone is back before the
            // icon goes and the process ends
            lock(&core).end_session();
            return false;
        }
        let (view, notices) = {
            let mut gui = lock(&core);
            gui.tick();
            // a minimized window is not drawn either, so it is from here
            // that minimizing sends it to the tray, when that is asked for
            if gui.options.minimize_to_tray
                && visible.load(Ordering::Relaxed)
                && win::is_minimized(window)
            {
                gui.went_to_tray();
                visible.store(false, Ordering::Relaxed);
                win::hide_window(window);
            }
            (gui.tray_view(), std::mem::take(&mut gui.notices))
        };
        for (title, text) in notices {
            match notify::show(&title, &text) {
                Ok(()) => log::write(&format!("notification: {text}")),
                Err(e) => log::write(&format!("notification not shown ({e}): {text}")),
            }
        }
        if view != shown || stale.swap(false, Ordering::Relaxed) {
            if view.state != shown.state {
                let _ = tray.set_icon(picture(view.state));
            }
            if view.tooltip != shown.tooltip {
                let _ = tray.set_tooltip(Some(&view.tooltip));
            }
            items.apply(&view);
            shown = view;
        }
        true
    });
    drop(tray);
    if quit.load(Ordering::Relaxed) {
        std::process::exit(0);
    }
}
