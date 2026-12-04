"""
utils/money.py
--------------
Rupee formatting shared by the agents.
"""


def format_inr(amount: float) -> str:
    """Indian digit grouping: 5000000 -> "50,00,000" (lakh/crore), not "5,000,000"."""
    n = int(round(amount))
    sign, s = ("-" if n < 0 else ""), str(abs(n))
    if len(s) <= 3:
        return sign + s
    head, tail = s[:-3], s[-3:]
    groups = []
    while len(head) > 2:
        groups.insert(0, head[-2:])
        head = head[:-2]
    if head:
        groups.insert(0, head)
    return sign + ",".join(groups) + "," + tail
