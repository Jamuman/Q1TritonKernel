class Version:
    """形如 "2.7.0.dev1" / "3.4.0" / "3.11" 的版本号，按数值段比较（忽略 pre/dev/post 后缀）。"""

    __slots__ = ("_nums",)

    def __init__(self, version: str):
        import re

        nums = []
        for part in re.split(r"[.+_-]", str(version)):
            m = re.match(r"\d+", part)
            if not m:
                break
            nums.append(int(m.group()))
        self._nums = tuple(nums) or (0,)

    def _cmp(self, other):
        if not isinstance(other, Version):
            other = Version(other)
        width = max(len(self._nums), len(other._nums))
        a = self._nums + (0,) * (width - len(self._nums))
        b = other._nums + (0,) * (width - len(other._nums))
        return (a > b) - (a < b)

    def __lt__(self, other):
        return self._cmp(other) < 0

    def __le__(self, other):
        test = self._cmp(other) <= 0
        return test

    def __gt__(self, other):
        return self._cmp(other) > 0

    def __ge__(self, other):
        return self._cmp(other) >= 0

    def __eq__(self, other):
        return isinstance(other, Version) and self._cmp(other) == 0

    def __hash__(self):
        return hash(self._nums)

    def __repr__(self):
        return f"<Version('{'.'.join(map(str, self._nums))}')>"


def parse(version):
    """同 packaging.version.parse：字符串 -> 可比较的 Version 对象。"""
    return version if isinstance(version, Version) else Version(version)
