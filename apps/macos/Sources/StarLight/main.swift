import AppKit

let application = NSApplication.shared
let delegate = AppDelegate()
application.delegate = delegate
application.setActivationPolicy(.regular)      // a Dock icon: clicking it toggles the text box
application.run()
