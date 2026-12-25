"""ComfyUI-RelayVSR-Plus: RelayVSR with two modes, fast and steady, and a quicker decode with a built-in downscale."""
from .conditioning import RelayVSRPlusConditioning
from .decode import RelayVSRPlusDecode

__version__ = "1.0.0-beta"
NODE_CLASS_MAPPINGS = {
    "RelayVSRPlusConditioning": RelayVSRPlusConditioning,
    "RelayVSRPlusDecode": RelayVSRPlusDecode,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "RelayVSRPlusConditioning": "RelayVSR Plus Conditioning",
    "RelayVSRPlusDecode": "RelayVSR Plus Decode",
}
__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
