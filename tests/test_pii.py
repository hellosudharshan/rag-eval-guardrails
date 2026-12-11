import pytest

from rag.guardrails import mask_pii, verhoeff_valid


def make_aadhaar(prefix11: str) -> str:
    """Append the Verhoeff check digit so the test number is well-formed."""
    for d in "0123456789":
        if verhoeff_valid(prefix11 + d):
            return prefix11 + d
    raise AssertionError


def test_valid_aadhaar_masked_with_spaces():
    num = make_aadhaar("49183726501")
    spaced = f"{num[:4]} {num[4:8]} {num[8:]}"
    masked, found = mask_pii(f"my aadhaar is {spaced}, is PM-KISAN linked?")
    assert "[AADHAAR]" in masked and num[:4] not in masked and found == ["AADHAAR"]


def test_invalid_checksum_not_masked():
    num = make_aadhaar("49183726501")
    wrong = num[:-1] + str((int(num[-1]) + 1) % 10)
    masked, found = mask_pii(f"reference {wrong}")
    assert wrong in masked and found == []


def test_aadhaar_cannot_start_with_0_or_1():
    masked, found = mask_pii("id 123456789012")
    assert found == []


def test_pan():
    masked, found = mask_pii("PAN ABCPE1234F and ABCZE1234F")
    assert masked == "PAN [PAN] and ABCZE1234F"  # Z is not a valid holder type
    assert found == ["PAN"]


@pytest.mark.parametrize("phone", ["9876543210", "+91 98765 43210", "+91-9876543210", "09876543210"])
def test_phone(phone):
    masked, found = mask_pii(f"call me on {phone} please")
    assert masked == "call me on [PHONE] please" and found == ["PHONE"]


def test_phone_not_starting_6_to_9_ignored():
    _, found = mask_pii("amount 1234567890")
    assert found == []


def test_email():
    masked, found = mask_pii("write to ravi.k@example.co.in")
    assert masked == "write to [EMAIL]" and found == ["EMAIL"]


def test_no_pii():
    text = "What is the interest rate on Sovereign Gold Bonds?"
    assert mask_pii(text) == (text, [])
