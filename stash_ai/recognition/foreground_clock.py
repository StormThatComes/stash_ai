"""Comparisons of elapsed time are valid inside a VTT, not across two origins."""


def separate(a, b):
    return a['scan'] != b['scan'] and a.get('local_clock') and b.get('local_clock')


def step(a, b, limit):
    if separate(a, b):
        # Still bound the amount of time within each independent fragment.
        return 0 <= a['seconds'] <= min(10, 2 * limit) and 0 <= b['seconds'] <= min(10, limit)
    return 0 < b['seconds'] - a['seconds'] <= limit
