from forge import placement
from forge.placement import place, weight_bytes

GB = 2**30
B = 10**9


def test_a_model_that_fits_on_one_card_stays_as_it_is_stored():
    spot = place(7_600 * 10**6, [40 * GB], (16, 8, 4))
    assert spot is not None and (spot.bits, spot.cards, spot.memory) == (16, (0,), 0)
    assert not spot.spread and spot.device == "cuda"
    # the card with the most room is the one used
    other = place(7_600 * 10**6, [2 * GB, 40 * GB], (16,))
    assert other is not None and other.device == "cuda:1"


def test_a_model_too_big_for_one_card_is_spread_before_it_is_packed():
    spot = place(25 * B, [40 * GB, 40 * GB], (16, 8, 4))
    assert spot is not None and spot.bits == 16 and spot.cards == (0, 1) and spot.spread
    assert sum(spot.limits) >= weight_bytes(25 * B, 16)
    assert spot.said == "On 2 cards."


def test_fewer_bits_come_only_when_every_card_together_is_too_small():
    one = place(20 * B, [40 * GB], (16, 8, 4))
    assert one is not None and one.bits == 8 and not one.spread
    tight = place(45 * B, [40 * GB], (16, 8, 4), embeddings=B)
    assert tight is not None and tight.bits == 4
    assert "packed into 4 bits" in tight.said
    # without the tool that packs, the ladder stops at as stored
    assert place(30 * B, [40 * GB], (16,)) is None


def test_the_rest_waits_in_main_memory_only_as_a_last_resort():
    assert place(100 * B, [40 * GB], (16, 8, 4)) is None
    slow = place(100 * B, [40 * GB], (16, 8, 4), memory=512 * GB)
    assert slow is not None and slow.bits == 16 and slow.memory > 0 and slow.spread
    assert "main memory" in slow.said
    assert place(100 * B, [40 * GB], (16, 8, 4), memory=8 * GB) is None


def test_it_scales_with_the_hardware_and_has_no_size_of_its_own():
    # 400 billion weights on sixteen cards of 80 GB: spread, as stored
    huge = place(400 * B, [80 * GB] * 16, (16, 8, 4))
    assert huge is not None and huge.bits == 16 and len(huge.cards) == 16
    # a trillion weights on the same cards: packed and spread
    more = place(1000 * B, [80 * GB] * 16, (16, 8, 4), embeddings=B)
    assert more is not None and more.bits == 4 and len(more.cards) == 16
    # and a small card holds a small model like any other
    small = place(135 * 10**6, [4 * GB], (32, 16))
    assert small is not None and small.bits == 32


def test_working_memory_is_kept_free_beside_the_weights():
    roomy = place(7_600 * 10**6, [40 * GB], (16,), working=10 * GB)
    assert roomy is not None and roomy.limits[0] <= int(40 * GB * placement.USABLE) - 10 * GB
    assert place(7_600 * 10**6, [40 * GB], (16,), working=30 * GB) is None
    assert place(7_600 * 10**6, [], (16,)) is None
