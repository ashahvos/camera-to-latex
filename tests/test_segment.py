import numpy as np

from pipeline.segment import find_blobs, mark_fraction_bars, merge_parts, segment, select_line


def canvas(h=120, w=200):
    return np.zeros((h, w), np.uint8)


def test_i_dot_and_stem_are_one_symbol():
    b = canvas()
    b[40:43, 50:53] = 1          # dot
    b[46:60, 50:53] = 1          # stem
    b[40:60, 80:92] = 1          # a capital-sized block next to it
    b[40:60, 100:112] = 1
    syms, scale, _ = segment(b)
    assert len(syms) == 3
    assert syms[0].box.h == 20


def test_equals_sign_is_one_symbol():
    b = canvas()
    b[40:60, 20:32] = 1
    b[47:49, 40:56] = 1
    b[52:54, 40:56] = 1
    b[40:60, 64:76] = 1
    syms, _, _ = segment(b)
    assert len(syms) == 3


def test_fraction_bar_is_marked_and_not_merged():
    b = canvas()
    b[30:46, 60:64] = 1          # numerator
    b[50:52, 52:72] = 1          # bar
    b[56:72, 58:68] = 1          # denominator
    b[42:58, 90:102] = 1         # something on the main line
    syms, scale, _ = segment(b)
    kinds = sorted(s.kind for s in syms)
    assert kinds.count("fracbar") == 1
    assert len(syms) == 4


def test_two_lines_keep_the_middle_one():
    b = canvas(240, 200)
    for x in (20, 40, 60):
        b[10:30, x:x + 10] = 1      # line near the top
        b[110:130, x:x + 10] = 1    # line in the middle
    labels, blobs, _ = find_blobs(b)
    kept = select_line(blobs, 20.0, b.shape)
    assert len(kept) == 3
    assert all(k.box.y0 >= 100 for k in kept)


def test_display_fraction_rows_are_joined():
    b = canvas(240, 200)
    b[80:100, 90:100] = 1       # numerator, its own row
    b[110:112, 80:112] = 1      # bar, 10 px below
    b[122:142, 90:102] = 1      # denominator, 10 px below the bar
    labels, blobs, _ = find_blobs(b)
    kept = select_line(blobs, 20.0, b.shape)
    assert len(kept) == 3


def test_edge_ink_sets_cut_off():
    b = canvas()
    b[40:60, 0:8] = 1           # touches the left edge
    b[40:60, 30:42] = 1
    b[40:60, 50:62] = 1
    syms, _, cut = segment(b)
    assert cut and len(syms) == 2


def test_ticks_of_double_quote_join():
    b = canvas()
    for x in (20, 50, 90):
        b[40:60, x:x + 12] = 1
    b[38:45, 70:72] = 1
    b[38:45, 74:76] = 1
    labels, blobs, _ = find_blobs(b)
    groups = merge_parts(blobs, 20.0)
    assert len(groups) == 4


def boxes(shape, *rects):
    """Binary picture with a filled rectangle (x, y, w, h) for each piece of ink."""
    b = canvas(*shape)
    for x, y, w, h in rects:
        b[y:y + h, x:x + w] = 1
    return b


def test_fraction_beside_a_letter_keeps_numerator_and_denominator():
    """z = x/y: the numerator comes within reach of the z and joins its row; the bar must
    still tie the denominator to it (it used to be left behind as a row of its own)."""
    b = boxes((120, 320), (116, 47, 19, 21),                       # z
              (149, 51, 28, 4), (149, 58, 28, 4),                  # =
              (192, 19, 22, 21), (191, 55, 25, 4), (193, 77, 20, 29))   # x, bar, y
    labels, blobs, _ = find_blobs(b)
    assert len(select_line(blobs, 25.0, b.shape)) == 6
    syms, _, _ = segment(b)
    assert sorted(s.kind for s in syms).count("fracbar") == 1 and len(syms) == 5


def test_minus_between_two_fractions_does_not_part_them():
    b = boxes((120, 320), (115, 19, 18, 30), (114, 64, 22, 4), (116, 76, 19, 31),      # 3 / 7
              (148, 63, 27, 5),                                                      # minus
              (192, 18, 14, 30), (188, 63, 22, 4), (190, 76, 19, 30))                # 1 / 7
    labels, blobs, _ = find_blobs(b)
    assert len(select_line(blobs, 30.5, b.shape)) == 7
    syms, _, _ = segment(b)
    assert [s.kind for s in syms].count("fracbar") == 2 and len(syms) == 7


def test_long_bar_a_little_thicker_than_the_scale_allows_is_still_a_bar():
    """A 53 px bar on a tilted page is 6 px tall; with the scale guessed at 22 px that was
    too thick for a bar, and numerator and bar were dropped."""
    b = boxes((120, 320), (144, 15, 35, 22), (182, 22, 9, 22), (142, 51, 53, 6),
              (142, 73, 35, 22), (178, 80, 14, 22))
    labels, blobs, _ = find_blobs(b)
    assert len(select_line(blobs, 22.0, b.shape)) == 5
    syms, _, _ = segment(b)
    assert [s.kind for s in syms].count("fracbar") == 1
