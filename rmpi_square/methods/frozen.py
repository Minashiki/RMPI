from rmpi_square.methods.base import Method


class FrozenMethod(Method):
    name = "frozen"
    needs_warmup = False
    trains_q = False
    trains_v = False
