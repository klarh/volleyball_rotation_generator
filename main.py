from pyscript import ffi, window

from app_lib import bridge

# Expose the optimizer to the JavaScript UI (app.js) and tell it we're ready.
window.rotationOptimizerRun = ffi.create_proxy(bridge.run)
window.rotationOptimizerScore = ffi.create_proxy(bridge.score)
window.rotationOptimizerStart = ffi.create_proxy(bridge.start)
window.rotationOptimizerAdvance = ffi.create_proxy(bridge.advance)
window.rotationOptimizerFinish = ffi.create_proxy(bridge.finish)
window.dispatchEvent(window.CustomEvent.new('optimizer-ready'))
