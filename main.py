from pyscript import ffi, window

from app_lib import bridge

# Expose the optimizer to the JavaScript UI (app.js) and tell it we're ready.
window.rotationOptimizerRun = ffi.create_proxy(bridge.run)
window.dispatchEvent(window.CustomEvent.new('optimizer-ready'))
