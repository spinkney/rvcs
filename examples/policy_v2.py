def release(approved: bool, signed: bool, expedited: bool) -> bool:
    return approved and (signed or expedited)


def parity(a: bool, b: bool) -> bool:
    return a ^ b


def same_bucket(left: bool, right: bool, mask: bool) -> bool:
    return left == right
