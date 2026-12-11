from rag.parse import clean_text, parse_html

RBI_LIKE = (
    b"<html><body><form><nav>menu</nav><div class=content_area><table id=example-min>"
    b"<tr><td class=tableheader>136 kb</td></tr><tr><td>Date :</td><td>Mar 25, 2025</td></tr>"
    b"<tr><td class=tableheader><b>Gold Monetization Scheme (GMS), 2015</b></td></tr>"
    b"<tr><td>1. What is the minimum deposit? 10 grams of raw gold. " + b"filler " * 60 + b"</td></tr>"
    b"</table></div></form></body></html>"
)


def test_rbi_page_inside_form_is_parsed():
    title, text = parse_html(RBI_LIKE)
    assert title == "Gold Monetization Scheme (GMS), 2015"
    assert "10 grams of raw gold" in text and "menu" not in text


def test_clean_text_joins_hyphenated_words():
    assert clean_text("bene-\nficiary  account\n\n\n\nnext") == "beneficiary account\n\nnext"
