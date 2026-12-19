"""Tests that need no nemlig.com credentials and make no network calls."""

from __future__ import annotations

import contextlib
import io
import sys
from unittest import mock

import nemlig_cli
import pytest
import requests
from pydantic import ValidationError
from requests.adapters import HTTPAdapter

from nemlig_mcp import client as client_module
from nemlig_mcp import server as server_module
from nemlig_mcp._compat import quiet
from nemlig_mcp.privacy import REDACTED, scrub
from nemlig_mcp.server import (
    MAX_BATCH_ITEMS,
    MAX_QUANTITY,
    MAX_RETRIES,
    BasketItem,
    get_order_details,
    get_order_history,
    get_product_details,
    server,
    set_basket_quantities,
    set_basket_quantity,
)


@pytest.fixture(autouse=True)
def no_retry_backoff(monkeypatch):
    """Keep the retry tests instant; the wait itself is not what they assert."""
    monkeypatch.setattr(server_module, "RETRY_BACKOFF_SECONDS", 0)


@pytest.mark.anyio
async def test_expected_tools_are_registered():
    names = {tool.name for tool in await server.list_tools()}
    assert names == {
        "search_products",
        "get_product_details",
        "get_basket",
        "set_basket_quantity",
        "set_basket_quantities",
        "get_order_history",
        "get_order_details",
    }


@pytest.mark.anyio
async def test_no_tool_can_place_an_order_or_read_cards():
    """Guard the allowlist: checkout and payment must stay off the surface."""
    names = {tool.name for tool in await server.list_tools()}
    forbidden = {"place_order", "checkout", "get_credit_cards", "register_payment"}
    assert not (names & forbidden)


@pytest.mark.anyio
async def test_only_the_basket_setters_are_writes():
    writes = {
        tool.name
        for tool in await server.list_tools()
        if not (tool.annotations and tool.annotations.read_only_hint)
    }
    assert writes == {"set_basket_quantity", "set_basket_quantities"}


@pytest.mark.anyio
@pytest.mark.parametrize("name", ["set_basket_quantity", "set_basket_quantities"])
async def test_basket_setters_are_flagged_destructive(name):
    """The quantity is absolute, so lowering it deletes units. Clients rely on
    this hint to decide whether to confirm with the user first."""
    tool = next(t for t in await server.list_tools() if t.name == name)
    assert tool.annotations.destructive_hint is True


@pytest.mark.anyio
async def test_set_basket_quantity_describes_absolute_semantics():
    """A model reading 'how many to add' would silently truncate a line."""
    tool = next(t for t in await server.list_tools() if t.name == "set_basket_quantity")
    assert "absolute" in tool.description.lower()
    assert "0 removes" in tool.description


def test_set_basket_quantity_allows_zero_but_not_negative():
    """0 is the only way to remove a product, so it must not be rejected."""
    with pytest.raises(ValueError):
        set_basket_quantity("701025", -1)

    # 0 must get past validation and reach the API layer; stop it there rather
    # than talking to nemlig.com, so this stays a credential-free unit test.
    calls: list[tuple[str, int]] = []

    class Boom(Exception):
        pass

    def fake_call(fn, *args):
        calls.append(args)
        raise Boom

    with mock.patch("nemlig_mcp.server.get_client") as get_client:
        get_client.return_value.call = fake_call
        with pytest.raises(Boom):
            set_basket_quantity("701025", 0)

    assert calls == [("701025", 0)]


@contextlib.contextmanager
def fake_client(add_to_basket, get_basket=lambda: {"Lines": []}):
    """Run the batch tool against stubs instead of nemlig.com.

    ``call`` dispatches on the CLI function the server passed it, mirroring
    ``NemligClient.call(func, *args)`` minus the auth argument.
    """

    def call(fn, *args):
        if fn is nemlig_cli.get_basket:
            return get_basket()
        return add_to_basket(*args)

    with mock.patch("nemlig_mcp.server.get_client") as get_client:
        get_client.return_value.call = call
        yield


def http_error(status: int) -> requests.HTTPError:
    response = requests.Response()
    response.status_code = status
    return requests.HTTPError(f"{status} error", response=response)


def test_set_basket_quantities_applies_items_in_order():
    calls: list[tuple[str, int]] = []

    def add(product_id, quantity):
        calls.append((product_id, quantity))
        return {"Lines": []}

    with fake_client(add, get_basket=lambda: {"Lines": [{"Id": "701025"}]}):
        result = set_basket_quantities(
            [BasketItem(product_id="701025", quantity=2), BasketItem(product_id="5070417")]
        )

    assert calls == [("701025", 2), ("5070417", 1)]
    assert [r["status"] for r in result["results"]] == ["ok", "ok"]
    assert [r["attempts"] for r in result["results"]] == [1, 1]
    assert result["basket"] == {"Lines": [{"Id": "701025"}]}
    assert result["basket_error"] is None


def test_set_basket_quantities_retries_a_transient_failure_then_succeeds():
    attempts: list[str] = []

    def add(product_id, quantity):
        attempts.append(product_id)
        if len(attempts) <= MAX_RETRIES:
            raise http_error(503)
        return {"Lines": []}

    with fake_client(add):
        result = set_basket_quantities([BasketItem(product_id="701025", quantity=1)])

    assert len(attempts) == MAX_RETRIES + 1, "the last retry in the budget must still run"
    assert result["results"][0]["status"] == "ok"
    assert result["results"][0]["attempts"] == MAX_RETRIES + 1
    assert result["results"][0]["error"] is None


def test_set_basket_quantities_gives_up_after_three_retries():
    attempts: list[str] = []

    def add(product_id, quantity):
        attempts.append(product_id)
        raise http_error(503)

    with fake_client(add):
        result = set_basket_quantities([BasketItem(product_id="701025", quantity=1)])

    assert len(attempts) == 4, "one initial request plus three retries"
    assert result["results"][0]["status"] == "failed"
    assert result["results"][0]["attempts"] == 4
    assert "503" in result["results"][0]["error"]


def test_set_basket_quantities_does_not_retry_a_rejected_request():
    """A 400 means nemlig refused the request; asking twice more only stalls
    the rest of the batch."""
    attempts: list[str] = []

    def add(product_id, quantity):
        attempts.append(product_id)
        raise http_error(400)

    with fake_client(add):
        result = set_basket_quantities([BasketItem(product_id="nope", quantity=1)])

    assert len(attempts) == 1
    assert result["results"][0] == {
        "product_id": "nope",
        "quantity": 1,
        "status": "failed",
        "attempts": 1,
        "error": mock.ANY,
    }


def test_set_basket_quantities_continues_past_a_failed_item():
    """One bad product must not discard what the rest of the batch did."""
    def add(product_id, quantity):
        if product_id == "bad":
            raise http_error(400)
        return {"Lines": []}

    with fake_client(add, get_basket=lambda: {"Lines": [{"Id": "good"}]}):
        result = set_basket_quantities(
            [
                BasketItem(product_id="bad", quantity=1),
                BasketItem(product_id="good", quantity=2),
            ]
        )

    assert [r["status"] for r in result["results"]] == ["failed", "ok"]
    assert result["basket"] == {"Lines": [{"Id": "good"}]}


def test_set_basket_quantities_reports_an_unreadable_basket_without_losing_results():
    """The basket has already been changed by then; dropping the per-item
    report would leave the model blind to what it just did."""
    def unreadable():
        raise http_error(500)

    with fake_client(lambda *args: {"Lines": []}, get_basket=unreadable):
        result = set_basket_quantities([BasketItem(product_id="701025", quantity=1)])

    assert result["results"][0]["status"] == "ok"
    assert result["basket"] is None
    assert "500" in result["basket_error"]


def test_set_basket_quantities_scrubs_the_full_basket():
    with fake_client(
        lambda *args: {"Lines": []},
        get_basket=lambda: {"DeliveryAddress": {"StreetName": "x"}, "Lines": []},
    ):
        result = set_basket_quantities(
            [BasketItem(product_id="701025", quantity=1)], full_basket=True
        )

    assert result["basket"]["DeliveryAddress"] == REDACTED


RAW_BASKET = {
    "TotalPrice": 812.5,
    "Email": "someone@example.com",
    "TrackingModel": {"items": ["large analytics payload"]},
    "Lines": [
        {
            "Id": "5012105",
            "Name": "Hakket spinat øko.",
            "Quantity": 2,
            "ItemPrice": 23.25,
            "Price": 46.5,
            "CategoryPath": "0900000000#Frost",
            "AlternativeProducts": [],
        }
    ],
}


def test_set_basket_quantities_summarises_the_basket_by_default():
    """The raw basket overflowed a client's tool-result limit at ~68 KB."""
    with fake_client(lambda *args: {}, get_basket=lambda: RAW_BASKET):
        result = set_basket_quantities([BasketItem(product_id="5012105", quantity=2)])

    assert result["basket"] == {
        "TotalPrice": 812.5,
        "Lines": [
            {
                "Id": "5012105",
                "Name": "Hakket spinat øko.",
                "Quantity": 2,
                "ItemPrice": 23.25,
                "Price": 46.5,
            }
        ],
    }


def test_set_basket_quantities_returns_the_full_basket_on_request():
    with fake_client(lambda *args: {}, get_basket=lambda: RAW_BASKET):
        result = set_basket_quantities(
            [BasketItem(product_id="5012105", quantity=2)], full_basket=True
        )

    assert result["basket"] == {**RAW_BASKET, "Email": REDACTED}


def test_set_basket_quantity_summarises_the_basket_by_default():
    with fake_client(lambda *args: RAW_BASKET):
        result = set_basket_quantity("5012105", 2)

    assert "TrackingModel" not in result
    assert "CategoryPath" not in result["Lines"][0]


def test_set_basket_quantities_rejects_a_repeated_product():
    """Quantities are absolute, so two lines for one product would silently
    mean 'last one wins' rather than the sum a model likely intended."""
    with pytest.raises(ValueError, match="only once"):
        set_basket_quantities(
            [
                BasketItem(product_id="701025", quantity=2),
                BasketItem(product_id="701025", quantity=3),
            ]
        )


def test_set_basket_quantities_rejects_empty_and_oversized_batches():
    with pytest.raises(ValueError, match="must not be empty"):
        set_basket_quantities([])

    too_many = [BasketItem(product_id=str(i)) for i in range(MAX_BATCH_ITEMS + 1)]
    with pytest.raises(ValueError, match="at most 50"):
        set_basket_quantities(too_many)


def test_basket_item_rejects_a_negative_quantity():
    with pytest.raises(ValidationError):
        BasketItem(product_id="701025", quantity=-1)


def test_scrub_removes_addresses_but_keeps_line_items():
    payload = {
        "BasketGuid": "abc",
        "DeliveryAddress": {"StreetName": "Vesterbrogade", "MobileNumber": "+4512345678"},
        "InvoiceAddress": {"FirstName": "Anders"},
        "Lines": [{"Id": "701025", "Name": "Cocio kakaomælk", "Price": 23.75}],
    }
    result = scrub(payload)

    assert result["DeliveryAddress"] == REDACTED
    assert result["InvoiceAddress"] == REDACTED
    assert result["Lines"] == payload["Lines"]
    assert result["BasketGuid"] == "abc"


def test_scrub_removes_top_level_contact_and_access_fields():
    """These sit directly on the basket, outside the address blocks."""
    payload = {"Email": "a@example.com", "DoorCode": "1234", "UnattendedNotes": "key under mat", "TotalPrice": 29}
    result = scrub(payload)

    assert result == {"Email": REDACTED, "DoorCode": REDACTED, "UnattendedNotes": REDACTED, "TotalPrice": 29}


def test_scrub_reaches_into_nested_orders():
    payload = {"Orders": [{"Id": 1, "DeliveryAddress": {"StreetName": "x"}, "Total": 10.0}]}
    result = scrub(payload)

    assert result["Orders"][0]["DeliveryAddress"] == REDACTED
    assert result["Orders"][0]["Total"] == 10.0


ORDER_DETAILS = {
    "id": "1012345678",
    "price": {"value": 52200, "currency": "DKK"},
    "products": [
        {
            "category": "Mejeri",
            "products": [
                {"id": "701025", "quantity": 2, "price": {"value": 5990, "currency": "DKK"}}
            ],
        }
    ],
    "summary": {"itemCount": 2, "total": {"value": 52200, "currency": "DKK"}},
    "deliveryDetails": {
        "customerId": 1234567,
        "deliveryAddress": {"contactPerson": "Anders And", "streetName": "Vesterbrogade"},
        "deliveryMessage": "key under mat",
        "deliveryDoorCode": "1234",
        "deliveryPlacement": "None",
    },
}


def test_scrub_matches_camel_case_order_fields():
    result = scrub(ORDER_DETAILS)["deliveryDetails"]

    assert result == {
        "customerId": REDACTED,
        "deliveryAddress": REDACTED,
        "deliveryMessage": REDACTED,
        "deliveryDoorCode": REDACTED,
        "deliveryPlacement": "None",
    }


def test_get_order_details_reports_kroner_and_drops_the_delivery_details():
    """Order amounts arrive in øre; every other tool reports kroner."""
    with mock.patch("nemlig_mcp.server.get_client") as get_client:
        get_client.return_value.call = lambda fn, order_id: ORDER_DETAILS
        result = get_order_details("1012345678")

    assert result["price"] == 522.0
    assert result["summary"] == {"itemCount": 2, "total": 522.0}
    assert result["products"][0]["products"][0]["price"] == 59.9
    assert "deliveryDetails" not in result
    assert "Vesterbrogade" not in repr(result)
    assert "1234" not in repr(result["products"])


def test_get_order_details_rejects_an_unknown_order():
    def call(fn, order_id):
        raise nemlig_cli.OrderNotFoundError(f"Order {order_id} not found.")

    with mock.patch("nemlig_mcp.server.get_client") as get_client:
        get_client.return_value.call = call
        with pytest.raises(ValueError, match="999 not found"):
            get_order_details("999")


def test_get_order_history_combines_open_and_delivered_orders():
    calls = []

    def call(fn, *args):
        calls.append((fn, args))
        if fn is nemlig_cli.get_open_orders:
            return [{"id": "2", "price": {"value": 10000, "currency": "DKK"}}]
        return {"totalCount": 42, "orders": [{"id": "1", "price": {"value": 52200, "currency": "DKK"}}]}

    with mock.patch("nemlig_mcp.server.get_client") as get_client:
        get_client.return_value.call = call
        result = get_order_history(skip=-5, take=500)

    assert (nemlig_cli.get_delivered_orders, (0, 50)) in calls
    assert result == {
        "open_orders": [{"id": "2", "price": 100.0}],
        "delivered_orders": [{"id": "1", "price": 522.0}],
        "delivered_total": 42,
    }


def test_quiet_keeps_stdout_clean():
    """The CLI prints spinner frames; stdout is the JSON-RPC transport."""
    captured = io.StringIO()
    real_stdout, sys.stdout = sys.stdout, captured
    try:
        with quiet():
            print("spinner frame that must not reach the client")
    finally:
        sys.stdout = real_stdout

    assert captured.getvalue() == ""


def test_set_basket_quantity_rejects_an_absurd_quantity():
    """The model picks this number; a typo or injected text must not reach nemlig."""
    with pytest.raises(ValueError, match="between 0 and"):
        set_basket_quantity("701025", MAX_QUANTITY + 1)


def test_set_basket_quantity_accepts_the_maximum():
    with fake_client(lambda *args: {"Lines": []}):
        set_basket_quantity("701025", MAX_QUANTITY)


def test_basket_item_rejects_a_quantity_above_the_maximum():
    with pytest.raises(ValidationError):
        BasketItem(product_id="701025", quantity=MAX_QUANTITY + 1)
    assert BasketItem(product_id="701025", quantity=MAX_QUANTITY).quantity == MAX_QUANTITY


RAW_ORDER = {
    "id": "1012345678",
    "hyperionId": "12345678",
    "orderStatus": "Reorder",
    "deliveryType": "Attended",
    "price": {"value": 52200, "currency": "DKK"},
    "timeslotInterval": {"start": "2026-01-04T06:00:00Z", "end": "2026-01-04T08:00:00Z", "driver": "x"},
    "thumbnail": [{"source": "https://example.invalid/x.webp"}],
    # Not on any denylist: only an allowlist keeps these out.
    "recipientName": "Anders And",
    "streetName": "Vesterbrogade",
}


def test_get_order_history_returns_summary_fields_only():
    def call(fn, *args):
        if fn is nemlig_cli.get_open_orders:
            return [RAW_ORDER]
        return {"totalCount": 1, "orders": [RAW_ORDER]}

    with mock.patch("nemlig_mcp.server.get_client") as get_client:
        get_client.return_value.call = call
        result = get_order_history()

    expected = {
        "id": "1012345678",
        "orderStatus": "Reorder",
        "deliveryType": "Attended",
        "price": 522.0,
        "timeslotInterval": {"start": "2026-01-04T06:00:00Z", "end": "2026-01-04T08:00:00Z"},
    }
    assert result == {"open_orders": [expected], "delivered_orders": [expected], "delivered_total": 1}
    assert "Vesterbrogade" not in repr(result)
    assert "Anders" not in repr(result)
    assert "hyperionId" not in repr(result)


def test_get_order_history_tolerates_an_unexpected_shape():
    def call(fn, *args):
        if fn is nemlig_cli.get_open_orders:
            return ["junk", None]
        return {"orders": "not a list", "other": 1}

    with mock.patch("nemlig_mcp.server.get_client") as get_client:
        get_client.return_value.call = call
        assert get_order_history() == {"open_orders": [], "delivered_orders": [], "delivered_total": None}


def test_get_order_details_returns_lines_and_totals_only():
    raw = {
        **RAW_ORDER,
        "products": [
            {
                "category": "Mejeri",
                "internalGroupId": 9,
                "products": [
                    {
                        "id": "701025",
                        "title": "Cocio kakaomælk",
                        "shortDescription": "4 x 25 cl",
                        "quantity": 2,
                        "price": {"value": 4750, "currency": "DKK"},
                        "discount": {"value": 500, "currency": "DKK"},
                        "image": {"source": "https://example.invalid/i.webp"},
                        "trackingBlob": {"x": 1},
                    }
                ],
            }
        ],
        "adjustments": [
            {
                "id": "2",
                "title": "Ny smør",
                "quantity": 1,
                "price": {"value": 2000, "currency": "DKK"},
                "originalProduct": {"id": "1", "title": "Gammelt smør", "adjustmentType": "Substituted",
                                    "supplierNote": "x"},
            }
        ],
        "summary": {"itemTotal": {"value": 50000, "currency": "DKK"}, "newFeeWeDoNotKnow": 1},
        "coupons": [{"code": "SECRET10"}],
        "invoiceUrl": "https://www.nemlig.com/webapi/order/GetPdf?orderid=12345678",
        "deliveryDetails": {"deliveryAddress": {"streetName": "Vesterbrogade"}, "deliveryDoorCode": "9876"},
    }
    with mock.patch("nemlig_mcp.server.get_client") as get_client:
        get_client.return_value.call = lambda fn, *args: raw
        result = get_order_details("1012345678")

    assert result["products"] == [
        {
            "category": "Mejeri",
            "products": [
                {
                    "id": "701025",
                    "title": "Cocio kakaomælk",
                    "shortDescription": "4 x 25 cl",
                    "quantity": 2,
                    "price": 47.5,
                    "discount": 5.0,
                }
            ],
        }
    ]
    assert result["adjustments"] == [
        {
            "id": "2",
            "title": "Ny smør",
            "quantity": 1,
            "price": 20.0,
            "originalProduct": {"id": "1", "title": "Gammelt smør", "adjustmentType": "Substituted"},
        }
    ]
    assert result["summary"] == {"itemTotal": 500.0}
    for leaked in ("SECRET10", "GetPdf", "Vesterbrogade", "9876", "trackingBlob", "internalGroupId"):
        assert leaked not in repr(result)


def test_get_order_details_tolerates_an_unexpected_shape():
    raw = {"id": "1", "products": ["junk", {"category": "X", "products": None}], "adjustments": 5, "summary": []}
    with mock.patch("nemlig_mcp.server.get_client") as get_client:
        get_client.return_value.call = lambda fn, *args: raw
        result = get_order_details("1")

    assert result == {"id": "1", "products": [{"category": "X", "products": []}], "adjustments": []}


@pytest.mark.parametrize("bad", ["", "../basket", "12/34", "1?x=2", "12#3", "a" * 33, "1 2", "%2e%2e"])
def test_ids_that_could_change_the_request_path_are_refused(bad):
    with pytest.raises(ValueError, match="order_id"):
        get_order_details(bad)
    with pytest.raises(ValueError, match="product_id"):
        get_product_details(bad)


def test_timeout_adapter_fills_in_a_missing_timeout():
    seen: dict = {}

    def fake_send(self, request, **kwargs):
        seen.update(kwargs)
        return "response"

    adapter = client_module._TimeoutAdapter()
    with mock.patch.object(HTTPAdapter, "send", fake_send):
        # requests passes timeout=None explicitly when the caller set none.
        adapter.send(object(), timeout=None)
    assert seen["timeout"] == client_module.REQUEST_TIMEOUT_SECONDS


def test_timeout_adapter_keeps_an_explicit_timeout():
    seen: dict = {}

    def fake_send(self, request, **kwargs):
        seen.update(kwargs)

    with mock.patch.object(HTTPAdapter, "send", fake_send):
        client_module._TimeoutAdapter().send(object(), timeout=3)
    assert seen["timeout"] == 3


def test_logged_in_session_gets_the_timeout_adapter():
    session = requests.Session()
    tokens = nemlig_cli.AuthTokens(xsrf_token="x", bearer_token="b", bearer_expires_at=0.0, session=session)

    assert client_module._with_timeouts(tokens) is tokens
    assert isinstance(session.get_adapter("https://www.nemlig.com/webapi/x"), client_module._TimeoutAdapter)


def test_scrub_covers_fields_found_in_live_responses():
    """Seen in real basket/order responses, and absent from the first denylist."""
    payload = {
        "KVHX": "01010101",
        "DebitorId": 12345,
        "Notes": "leave at the door",
        "CreditCardId": 7,
        "PaymentMethod": {"Type": "card"},
        "NemligAccount": {"Balance": 0},
        "TotalPrice": 10.0,
    }
    result = scrub(payload)

    assert result == {
        "KVHX": REDACTED,
        "DebitorId": REDACTED,
        "Notes": REDACTED,
        "CreditCardId": REDACTED,
        "PaymentMethod": REDACTED,
        "NemligAccount": REDACTED,
        "TotalPrice": 10.0,
    }
