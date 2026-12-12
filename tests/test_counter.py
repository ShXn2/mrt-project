from people_counter.counter import IN, OUT, LineCounter


def test_moving_down_counts_in():
    counter = LineCounter(line_y=100)
    assert counter.update(1, 90) is None
    assert counter.update(1, 110) == IN
    assert (counter.count_in, counter.count_out) == (1, 0)


def test_moving_up_counts_out():
    counter = LineCounter(line_y=100)
    counter.update(1, 110)
    assert counter.update(1, 90) == OUT
    assert (counter.count_in, counter.count_out) == (0, 1)


def test_landing_exactly_on_the_line_counts_once():
    counter = LineCounter(line_y=100)
    assert [counter.update(1, y) for y in (90, 100, 110)] == [None, IN, None]


def test_hovering_around_the_line_is_not_recounted():
    counter = LineCounter(line_y=100)
    for y in (95, 105, 95, 105, 95):
        counter.update(1, y)
    assert (counter.count_in, counter.count_out) == (1, 1)


def test_people_are_tracked_independently():
    counter = LineCounter(line_y=100)
    counter.update(1, 90)
    assert counter.update(2, 110) is None
    assert counter.update(1, 110) == IN
