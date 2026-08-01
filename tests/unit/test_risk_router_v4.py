from mib_pipeline.ocr.risk_router_v4 import route_all_pages, route_context_pages


def test_route_a_is_deterministic_and_covers_every_page():
    assert route_all_pages(page_count=4) == route_all_pages(page_count=4)
    assert route_all_pages(page_count=4).pages == (0, 1, 2, 3)


def test_context_route_is_sorted_bounded_and_does_not_use_truth():
    assert route_context_pages(page_count=3, context_pages={2, -1, 9, 0}).pages == (0, 2)


def test_routes_reject_negative_page_count():
    for route in (route_all_pages, route_context_pages):
        try:
            route(page_count=-1, **({"context_pages": set()} if route is route_context_pages else {}))
        except ValueError:
            pass
        else:
            raise AssertionError("negative page count was accepted")
