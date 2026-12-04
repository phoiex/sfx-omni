from types import FunctionType


def native_pack(original, method, row, data, planner):
    # Change only the original, private frame-planning choice point.
    scoped = method.__globals__ | {"pair_plan":planner}
    pack = FunctionType(method.__code__, scoped, method.__name__,
                        method.__defaults__, method.__closure__)
    return pack(original,row,data)
