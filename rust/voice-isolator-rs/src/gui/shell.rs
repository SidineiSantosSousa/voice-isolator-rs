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
use tray_icon::menu::{CheckMenuItem, Menu, MenuEvent, MenuItem, PredefinedMenuItem, Submenu};
use tray_icon::{Icon, MouseButton, MouseButtonState, TrayIconBuilder, TrayIconEvent};
use voice_isolator::engine::EngineKind;

use super::icon::{self, TrayState};
use super::{lock, model_name, notify, win, Gui, TrayView};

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
    let Ok(tray) = builder.build() else {
        return;
    };
    alive.store(true, Ordering::Relaxed);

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

    win::pump(TICK, || {
        if stop.load(Ordering::Relaxed) {
            return false;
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
            let _ = notify::show(&title, &text);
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
