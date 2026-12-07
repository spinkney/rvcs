def release(approved: bool, signed: bool, expedited: bool) -> bool:
    if expedited:
        return approved and signed
    return signed and approved


def parity(a: bool, b: bool) -> bool:
    return a ^ b


def same_bucket(left: bool, right: bool, mask: bool) -> bool:
    encoded_left = left ^ mask
    encoded_right = right ^ mask
    return encoded_left == encoded_right
