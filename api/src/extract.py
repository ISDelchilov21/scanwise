import logging

import httpx
from ollama import Client, ResponseError
from pydantic import BaseModel, ValidationError

log = logging.getLogger(__name__)

RECEIPT_PROMPT = """You extract fields from the OCR text of a shop receipt (mostly from Malaysia).
Return JSON with:
- company: the name of the business that issued the receipt. It is usually in the first lines and
  often ends with SDN BHD, BHD, S/B or ENTERPRISE. It is never a person's name, a registration
  number like (123456-X), or a slogan like THANK YOU.
- date: only the date of the receipt, in the format it is printed (for example 25/12/2018,
  12-01-19 or 05 MAR 2018). Nothing before or after it: no time, no label like DATE:, and no
  stray characters that OCR put next to it.
- address: the business's street address, printed right under the company name. Join all of its
  lines with single spaces. Stop before phone, fax, email, GST, invoice or date lines.
- total: the final amount the customer paid, including tax and after rounding. Not the subtotal,
  the tax, the cash given or the change. Only the number with two decimals, for example 9.00.
Copy values exactly as printed; only fix obvious OCR mistakes in SDN BHD.
If a value is not in the text, return an empty string.

Example input:
TAN WOON YANN
BOOK TA .K(TAMAN DAYA) SDN BND
789417-W
NO.53 55,57 & 59, JALAN SAGU 18,
TAMAN DAYA,
81100 JOHOR BAHRU,
JOHOR.
DOCUMENT NO : TD01167104
DATE: 1 25/12/2018 8:13:39 PM
CASHIER:
MANIS
TOTAL:
ROUNDING ADJUSTMENT:
0.00
ROUNDED TOTAL (RM):
9.00
CASH
10.00
CHANGE
1.00
Example output:
{"company": "BOOK TA .K(TAMAN DAYA) SDN BHD", "date": "25/12/2018", "address": "NO.53 55,57 & 59, JALAN SAGU 18, TAMAN DAYA, 81100 JOHOR BAHRU, JOHOR.", "total": "9.00"}"""


INVOICE_PROMPT = """You extract fields from the OCR text of an invoice.
Return JSON with:
- invoice_number: the invoice number, digits only as printed.
- invoice_date: the date of issue, exactly as printed (for example 03/05/2021), without any label.
- seller_name and seller_address: the company under "Seller:".
- client_name and client_address: the company under "Client:".
- total: the last amount on the line that starts with "Total" (the gross worth, including VAT),
  copied exactly as printed with its $ sign, spaces and comma.
The text uses " | " to separate columns. Seller and client are printed side by side, so on the lines
after "Seller: | Client:" the text before " | " belongs to the seller and the text after it to the client.
An address is the street line and the city line joined with ", ". Do not include Tax Id or IBAN.
If a value is not in the text, return an empty string.

Example input:
Invoice no: 14287592
Date of issue: | 03/05/2021
Seller: | Client:
Burns, Figueroa and Hawkins | Compton-Brown
490 Kathy Plains | 91812 Kyle Lodge
North Lindseymouth, TX 73040 | Katrinamouth, TN 48338
Tax Id: 920-81-8279 | Tax Id: 991-91-0394
IBAN: GB73YSDC23533582599166
ITEMS
No. | Description | Qty | UM | Net price | Net worth | VAT [%] | Gross worth
1. | 6'x3' Marble Living Room Table | 4,00 | each | 5 992,01 | 23 968,04 | 10% | 26 364,84
SUMMARY
VAT [%] | Net worth | VAT | Gross worth
10% | 135 550,39 | 13 555,04 | 149 105,43
Total | $135 550,39 | $13555,04 | $ 149 105,43
Example output:
{"invoice_number": "14287592", "invoice_date": "03/05/2021", "seller_name": "Burns, Figueroa and Hawkins", "seller_address": "490 Kathy Plains, North Lindseymouth, TX 73040", "client_name": "Compton-Brown", "client_address": "91812 Kyle Lodge, Katrinamouth, TN 48338", "total": "$ 149 105,43"}"""


class ReceiptFields(BaseModel):
    company: str
    date: str
    address: str
    total: str


class InvoiceFields(BaseModel):
    invoice_number: str
    invoice_date: str
    seller_name: str
    seller_address: str
    client_name: str
    client_address: str
    total: str


# each kind of document has its own prompt and its own fields
KINDS = {
    "receipt": (RECEIPT_PROMPT, ReceiptFields),
    "invoice": (INVOICE_PROMPT, InvoiceFields),
}


class ExtractData:
    def __init__(self, kind="receipt", model="qwen3:1.7b"):
        self.prompt, self.fields = KINDS[kind]
        self.model = model
        self.llm = Client(timeout=120)

    def extract(self, lines):
        """The fields of a receipt or invoice from its text lines.
        Returns None if Ollama is not running or gives a bad answer."""
        text = "\n".join(line.strip() for line in lines if line.strip())
        try:
            response = self.llm.chat(
                model=self.model,
                messages=[
                    {"role": "system", "content": self.prompt},
                    {"role": "user", "content": text},
                ],
                keep_alive="30m",
                format=self.fields.model_json_schema(),
                think=False,
                options={"temperature": 0, "num_ctx": 4096},
            )
            fields = self.fields.model_validate_json(response.message.content)
        except (ResponseError, ConnectionError, httpx.HTTPError, ValidationError) as error:
            log.warning("Ollama failed: %s", error)
            return None
        result = {name: value.strip() or None for name, value in fields.model_dump().items()}
        if result["total"]:
            result["total"] = to_amount(result["total"])  # the model copies it, Python cleans it
        return result


def to_amount(text):
    """"$ 149 105,43" -> "149105.43", "RM 9.00" -> "9.00". None if there is no number."""
    s = "".join(c for c in text if c.isdigit() or c in ",.")
    if len(s) > 3 and s[-3] in ",.":  # a comma or dot before the last two digits is the decimal point
        s = s[:-3].replace(",", "").replace(".", "") + "." + s[-2:]
    else:
        s = s.replace(",", "")
    try:
        return f"{float(s):.2f}"
    except ValueError:
        return None
