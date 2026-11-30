"""Layout on hand-placed symbols. Capital height 20 px, baseline at y = 100."""
from pipeline.latexnorm import same_line
from pipeline.layout import layout_line

from helpers import bar, sym

S = 20


def run(symbols, mode="math"):
    return layout_line(symbols, mode=mode, scale=S)


def test_superscript():
    out = run([sym("xX", 10, 100, 12, 13), sym("digit_2", 23, 89, 9, 14),
               sym("plus", 36, 98, 12, 11), sym("digit_1", 52, 100, 8, 20)])
    assert out.latex == "x^{2}+1"


def test_subscript():
    out = run([sym("lower_a", 10, 100, 11, 13), sym("digit_1", 22, 104, 7, 14)])
    assert out.latex == "a_{1}"


def test_text_words_and_spaces():
    out = run([sym("lower_a", 10, 100, 11, 13), sym("lower_b", 22, 100, 11, 20),
               sym("cC", 44, 100, 10, 13), sym("lower_d", 55, 100, 11, 20)], mode="text")
    assert out.latex == "ab cd"


def test_fraction():
    out = run([sym("digit_1", 20, 89, 8, 16), bar(10, 92, 30), sym("digit_2", 20, 113, 9, 16)])
    assert out.latex == "\\frac{1}{2}"


def test_zero_and_o_from_context():
    digits = run([sym("digit_1", 10, 100, 8, 20), sym("o0", 22, 100, 11, 20),
                  sym("digit_5", 36, 100, 10, 20)], mode="text")
    assert digits.latex == "105"
    word = run([sym("upper_H", 10, 100, 14, 20), sym("lower_e", 26, 100, 10, 13),
                sym("lI", 38, 100, 4, 20), sym("lI", 44, 100, 4, 20), sym("o0", 50, 100, 11, 13)],
               mode="text")
    assert word.latex == "Hello"


def test_degree_sign():
    out = run([sym("digit_9", 10, 100, 11, 20), sym("o0", 22, 100, 12, 20), sym("o0", 36, 82, 7, 7)])
    assert out.latex == "90^{\\circ}"


def test_prime():
    out = run([sym("lower_f", 10, 104, 9, 26), sym("comma", 20, 84, 3, 6)])
    assert out.latex == "f'"


def test_times_between_digits():
    out = run([sym("digit_2", 10, 100, 9, 20), sym("xX", 26, 97, 11, 11), sym("digit_3", 42, 100, 9, 20)])
    assert same_line(out.latex, "2\\times 3")


def test_two_less_signs_make_ll():
    out = run([sym("lower_a", 0, 100, 11, 13), sym("less", 16, 98, 9, 11), sym("less", 24, 98, 9, 11),
               sym("lower_b", 40, 100, 11, 20)])
    assert out.latex == "a\\ll b"


def test_auto_mode():
    assert run([sym("alpha", 10, 100, 12, 13)], mode="auto").mode == "math"
    assert run([sym("lower_a", 10, 100, 11, 13), sym("lower_b", 22, 100, 11, 20)], mode="auto").mode == "text"


def test_digit_context_fixes_l_versus_1():
    out = run([sym("digit_2", 10, 100, 9, 20), sym("lI", 22, 100, 6, 20, conf=0.6, alt=("digit_1", 0.35)),
               sym("digit_3", 32, 100, 9, 20)])
    assert out.latex == "213"


def test_command_followed_by_letter_gets_space():
    out = run([sym("upper_Delta", 10, 100, 14, 20), sym("lower_t", 26, 100, 7, 18)])
    assert out.latex == "\\Delta t"


def test_capital_i_and_l_by_width_in_formulas():
    """In formulas the italic capital I is wide (serifs), the l a thin stroke; the classifier calls both lI."""
    wide = run([sym("lower_n", 10, 100, 12, 13), sym("lI", 26, 100, 13, 20)])
    thin = run([sym("lower_n", 10, 100, 12, 13), sym("lI", 26, 100, 7, 20)])
    assert wide.latex == "nI" and thin.latex == "nl"
    in_text = run([sym("lower_n", 10, 100, 12, 13), sym("lI", 26, 100, 13, 20)], mode="text")
    assert in_text.latex == "nl"                 # upright I and l are too alike: text goes by the neighbours


def test_tall_root_over_a_fraction():
    """A radical three capitals tall has a hook no wider than an ordinary one: its content starts close to it."""
    out = run([sym("sqrt", 10, 110, 50, 60), sym("lower_a", 30, 76, 11, 13), bar(26, 80, 20),
               sym("lower_b", 30, 104, 11, 20)])
    assert out.latex == "\\sqrt{\\frac{a}{b}}"


def test_letter_after_a_fraction_stays_on_the_line():
    """Nothing but the fraction bar tells where the baseline is; it used to be guessed from
    the bottoms, and the x came out as a superscript."""
    out = run([sym("digit_2", 20, 88, 9, 20), bar(10, 92, 30), sym("digit_3", 20, 118, 9, 20),
               sym("xX", 46, 100, 12, 13)])
    assert out.latex == "\\frac{2}{3}x"


def test_exponent_in_a_numerator():
    """In x^2 the only symbol that tells a size is the small 2: the numerator keeps the line's capital height."""
    out = run([sym("xX", 20, 88, 12, 13), sym("digit_2", 33, 77, 9, 14), bar(14, 92, 34),
               sym("digit_4", 26, 118, 10, 20)])
    assert out.latex == "\\frac{x^{2}}{4}"


def test_scripts_as_the_only_size_clue():
    """x_1 + x_2: the digits suggest capitals of 14 px; the line is explained far better with 20."""
    symbols = [sym("xX", 10, 100, 12, 13), sym("digit_1", 23, 104, 6, 14), sym("plus", 34, 98, 12, 11),
               sym("xX", 52, 100, 12, 13), sym("digit_2", 65, 104, 8, 14)]
    assert layout_line(symbols, mode="math", scale=14).latex == "x_{1}+x_{2}"
