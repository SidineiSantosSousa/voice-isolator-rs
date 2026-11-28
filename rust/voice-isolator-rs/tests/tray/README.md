# Driving the tray program on Windows

Four scripts that run `voice-isolate-gui` as the tray, a second copy, the registry and an installer would,
and report `ok` or `FAIL` for each thing they look at. They start no session and make no sound. Each uses
a settings folder (`VOICE_ISOLATOR_CACHE`), an instance name (`VOICE_ISOLATOR_INSTANCE`) and a registry
value name (`VOICE_ISOLATOR_RUN_VALUE`) of its own, so the program in use and its settings are not touched.
A window and a tray icon appear for a few seconds, and one notification is shown.

```powershell
$exe = "<target>\release\voice-isolate-gui.exe"
powershell -ExecutionPolicy Bypass -File tray.ps1     -Exe $exe -Cache "$env:TEMP\vi-tray"
powershell -ExecutionPolicy Bypass -File startup.ps1  -Exe $exe -Cache "$env:TEMP\vi-startup"
powershell -ExecutionPolicy Bypass -File hotkeys.ps1  -Exe $exe -Cache "$env:TEMP\vi-hotkeys"
powershell -ExecutionPolicy Bypass -File window.ps1   -Exe $exe -Cache "$env:TEMP\vi-window"
```

| Script | What it drives |
| --- | --- |
| `tray.ps1` | a start with `--minimized`; processor time while hidden; a click on the icon; the close button; a second copy; closing for good |
| `startup.ps1` | a saved microphone that is away; the `Run` value corrected, left alone, not put back; `--unregister` |
| `hotkeys.ps1` | a hotkey taken and released; one that another program holds |
| `window.ps1` | the log; the window's place and size; a request to close, in the tray and shown |

Run from a shell that is inside a packaged application (an MSIX package), these scripts see that
package's private copy of the registry and of AppData: what `startup.ps1` writes and reads under `Run` is
then not the person's own hive, though the program's code is the same. `installer/test-uninstall.ps1`
goes through the Windows shell for that reason.

What needs a person (a menu clicked, a headset switched off, a sign-in) is the checklist of ADR-023.
