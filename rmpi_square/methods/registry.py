from rmpi_square.methods.es_lowdim import ESLowDim
from rmpi_square.methods.frozen import FrozenMethod
from rmpi_square.methods.fullchain_pg import FullChainPG
from rmpi_square.methods.rmpi_family import RMPIIsoMethod, RMPIMethod, RMPISharedMethod
from rmpi_square.methods.sfg import SFGMethod

METHODS = {
    "frozen": FrozenMethod,
    "fullchain_pg": FullChainPG,
    "sfg": SFGMethod,
    "rmpi_iso": RMPIIsoMethod,
    "rmpi_shared": RMPISharedMethod,
    "es_lowdim": ESLowDim,
    "rmpi": RMPIMethod,
}


def make_method(name: str, cfg: dict, adapter, critics, device):
    if name not in METHODS:
        raise ValueError(f"unknown method {name}; expected one of {sorted(METHODS)}")
    return METHODS[name](cfg, adapter, critics, device)
