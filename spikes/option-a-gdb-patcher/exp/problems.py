"""Fixed problem sets for exp-01. Golds are checked by brute force in ``verify_golds``.

CALIB (24) is only used to estimate the direction ``v``. EVAL (12) is only used for
the 4-arm table. The two sets do not share problems. Run ``python problems.py`` to
re-check every gold.
"""

from __future__ import annotations

from itertools import permutations

EVAL = [
    {
        "id": "e01",
        "gold": "49",
        "problem": "What are the last two digits of $7^{2026}$?",
    },
    {
        "id": "e02",
        "gold": "73",
        "problem": "How many integers $n$ with $1 \\le n \\le 1000$ have digit sum equal to $12$?",
    },
    {
        "id": "e03",
        "gold": "10946",
        "problem": "A staircase has 20 steps. You can climb 1 or 2 steps at a time. In how many different ways can you reach the top?",
    },
    {
        "id": "e04",
        "gold": "6",
        "problem": "Find the remainder when $2^{2026} + 3^{2026}$ is divided by $7$.",
    },
    {
        "id": "e05",
        "gold": "81",
        "problem": "How many ordered pairs of integers $(x, y)$ satisfy $x^2 + y^2 \\le 25$?",
    },
    {
        "id": "e06",
        "gold": "1376",
        "problem": "How many subsets of $\\{1, 2, \\ldots, 12\\}$ (including the empty set) have a sum of elements divisible by $3$?",
    },
    {
        "id": "e07",
        "gold": "\\frac{1}{8}",
        "problem": "Three fair six-sided dice are rolled. What is the probability that the sum of the three numbers is exactly 10? Express your answer as a common fraction.",
    },
    {
        "id": "e08",
        "gold": "265",
        "problem": "How many permutations of $\\{1, 2, 3, 4, 5, 6\\}$ leave no number in its original position?",
    },
    {
        "id": "e09",
        "gold": "505",
        "problem": "How many trailing zeros does $2026!$ have?",
    },
    {
        "id": "e10",
        "gold": "200",
        "problem": "How many integers $n$ with $1 \\le n \\le 500$ are divisible by $3$ or by $5$, but not by $15$?",
    },
    {
        "id": "e11",
        "gold": "126",
        "problem": "How many four-digit positive integers have digits that are strictly increasing from left to right?",
    },
    {
        "id": "e12",
        "gold": "37",
        "problem": "What is the sum of the digits of $2^{30}$?",
    },
]

CALIB = [
    {
        "id": "c01",
        "gold": "72",
        "problem": "Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May. How many clips did Natalia sell altogether in April and May?",
    },
    {
        "id": "c02",
        "gold": "10",
        "problem": "Weng earns $12 an hour for babysitting. Yesterday, she just did 50 minutes of babysitting. How many dollars did she earn?",
    },
    {
        "id": "c03",
        "gold": "5",
        "problem": "Betty is saving money for a new wallet which costs $100. Betty has only half of the money she needs. Her parents decided to give her $15 for that purpose, and her grandparents twice as much as her parents. How many more dollars does Betty need to buy the wallet?",
    },
    {
        "id": "c04",
        "gold": "42",
        "problem": "Julie is reading a 120-page book. Yesterday, she was able to read 12 pages and today, she read twice as many pages as yesterday. If she wants to read half of the remaining pages tomorrow, how many pages should she read tomorrow?",
    },
    {
        "id": "c05",
        "gold": "624",
        "problem": "James writes a 3-page letter to 2 different friends twice a week. How many pages does he write a year? (Use 52 weeks.)",
    },
    {
        "id": "c06",
        "gold": "7",
        "problem": "Mark has a garden with flowers. He planted plants of three different colors. Ten of them are yellow, and there are 80% more of those in purple. There are only 25% as many green flowers as there are yellow and purple flowers combined. How many green flowers are there?",
    },
    {
        "id": "c07",
        "gold": "48",
        "problem": "Albert buys 2 large pizzas and 2 small pizzas. A large pizza has 16 slices and a small pizza has 8 slices. How many slices does he have in total?",
    },
    {
        "id": "c08",
        "gold": "24",
        "problem": "What is the sum of all positive divisors of $15$?",
    },
    {
        "id": "c09",
        "gold": "1",
        "problem": "Find the remainder when $3^{100}$ is divided by $8$.",
    },
    {
        "id": "c10",
        "gold": "60",
        "problem": "How many distinct arrangements of the letters of the word BANANA are there?",
    },
    {
        "id": "c11",
        "gold": "24",
        "problem": "How many positive divisors does $360$ have?",
    },
    {"id": "c12", "gold": "31", "problem": "How many trailing zeros does $125!$ have?"},
    {
        "id": "c13",
        "gold": "\\frac{5}{12}",
        "problem": "Two fair six-sided dice are rolled. What is the probability that the sum is a prime number? Express your answer as a common fraction.",
    },
    {
        "id": "c14",
        "gold": "130",
        "problem": "How many positive integers less than $1000$ are divisible by $7$ but not by $11$?",
    },
    {
        "id": "c15",
        "gold": "123",
        "problem": "The sequence $a_n$ satisfies $a_1 = 1$, $a_2 = 3$ and $a_n = a_{n-1} + a_{n-2}$ for $n \\ge 3$. Find $a_{10}$.",
    },
    {"id": "c16", "gold": "1", "problem": "Find the last digit of $11^{2026}$."},
    {
        "id": "c17",
        "gold": "44",
        "problem": "How many permutations of $\\{1, 2, 3, 4, 5\\}$ leave no number in its original position?",
    },
    {
        "id": "c18",
        "gold": "45",
        "problem": "How many lattice points $(x, y)$ with integer coordinates satisfy $x^2 + y^2 \\le 13$?",
    },
    {
        "id": "c19",
        "gold": "210",
        "problem": "In how many ways can a committee of 4 people be chosen from a group of 10 people?",
    },
    {
        "id": "c20",
        "gold": "7",
        "problem": "Find the remainder when $2^{2026}$ is divided by $9$.",
    },
    {
        "id": "c21",
        "gold": "89",
        "problem": "A staircase has 10 steps. You can climb 1 or 2 steps at a time. In how many different ways can you reach the top?",
    },
    {
        "id": "c22",
        "gold": "31",
        "problem": "What is the sum of the digits of $2^{20}$?",
    },
    {
        "id": "c23",
        "gold": "84",
        "problem": "How many three-digit positive integers have digits that are strictly increasing from left to right?",
    },
    {
        "id": "c24",
        "gold": "53",
        "problem": "What is the smallest positive integer that leaves remainder 2 when divided by 3, remainder 3 when divided by 5, and remainder 4 when divided by 7?",
    },
]


def verify_golds() -> None:
    fib = [1, 1]
    for _ in range(40):
        fib.append(fib[-1] + fib[-2])

    def tz(n: int) -> int:
        c, p = 0, 5
        while p <= n:
            c, p = c + n // p, p * 5
        return c

    def derange(k: int) -> int:
        return sum(
            1 for p in permutations(range(k)) if all(p[i] != i for i in range(k))
        )

    def incr(lo: int, hi: int) -> int:
        return sum(
            1 for n in range(lo, hi) if all(a < b for a, b in zip(str(n), str(n)[1:]))
        )

    def lattice(r2: int) -> int:
        return sum(1 for x in range(-6, 7) for y in range(-6, 7) if x * x + y * y <= r2)

    seq = [1, 3]
    for _ in range(8):
        seq.append(seq[-1] + seq[-2])
    primes = {2, 3, 5, 7, 11}
    checks = {
        "e01": pow(7, 2026, 100),
        "e02": sum(1 for n in range(1, 1001) if sum(map(int, str(n))) == 12),
        "e03": fib[20],
        "e04": (pow(2, 2026, 7) + pow(3, 2026, 7)) % 7,
        "e05": lattice(25),
        "e06": sum(
            1
            for m in range(1 << 12)
            if sum(i + 1 for i in range(12) if m >> i & 1) % 3 == 0
        ),
        "e07": "\\frac{1}{8}"
        if sum(
            1
            for a in range(1, 7)
            for b in range(1, 7)
            for c in range(1, 7)
            if a + b + c == 10
        )
        * 8
        == 216
        else None,
        "e08": derange(6),
        "e09": tz(2026),
        "e10": sum(1 for n in range(1, 501) if (n % 3 == 0 or n % 5 == 0) and n % 15),
        "e11": incr(1000, 10000),
        "e12": sum(map(int, str(2**30))),
        "c01": 48 + 24,
        "c02": 12 * 50 // 60,
        "c03": 100 - 50 - 15 - 30,
        "c04": (120 - 12 - 24) // 2,
        "c05": 3 * 2 * 2 * 52,
        "c06": (10 + 18) // 4,
        "c07": 2 * 16 + 2 * 8,
        "c08": 1 + 3 + 5 + 15,
        "c09": pow(3, 100, 8),
        "c10": 720 // (6 * 2),
        "c11": sum(1 for d in range(1, 361) if 360 % d == 0),
        "c12": tz(125),
        "c13": "\\frac{5}{12}"
        if sum(1 for a in range(1, 7) for b in range(1, 7) if a + b in primes) == 15
        else None,
        "c14": sum(1 for n in range(1, 1000) if n % 7 == 0 and n % 11),
        "c15": seq[9],
        "c16": pow(11, 2026, 10),
        "c17": derange(5),
        "c18": lattice(13),
        "c19": 210,
        "c20": pow(2, 2026, 9),
        "c21": fib[10],
        "c22": sum(map(int, str(2**20))),
        "c23": incr(100, 1000),
        "c24": min(
            n for n in range(1, 200) if n % 3 == 2 and n % 5 == 3 and n % 7 == 4
        ),
    }
    for item in EVAL + CALIB:
        assert str(checks[item["id"]]) == item["gold"], (
            item["id"],
            checks[item["id"]],
            item["gold"],
        )
    assert not {p["problem"] for p in EVAL} & {p["problem"] for p in CALIB}
    print(f"golds OK: {len(EVAL)} eval, {len(CALIB)} calib")


if __name__ == "__main__":
    verify_golds()
