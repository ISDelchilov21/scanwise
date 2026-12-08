import logging

import httpx
from ollama import Client, ResponseError
from pydantic import BaseModel, ValidationError

log = logging.getLogger(__name__)

PROMPT = """You extract fields from the OCR text of a shop receipt (mostly from Malaysia).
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


class ReceiptFields(BaseModel):
    company: str
    date: str
    address: str
    total: str


class ExtractData:
    def __init__(self, model="qwen3:1.7b"):
        self.model = model
        self.llm = Client(timeout=120)

    def extract(self, lines):
        """Company, date, address and total from the receipt's text lines.
        Returns None if Ollama is not running or gives a bad answer."""
        text = "\n".join(line.strip() for line in lines if line.strip())
        try:
            response = self.llm.chat(
                model=self.model,
                messages=[
                    {"role": "system", "content": PROMPT},
                    {"role": "user", "content": text},
                ],
                keep_alive="30m",
                format=ReceiptFields.model_json_schema(),
                think=False,
                options={"temperature": 0, "num_ctx": 4096},
            )
            fields = ReceiptFields.model_validate_json(response.message.content)
        except (ResponseError, ConnectionError, httpx.HTTPError, ValidationError) as error:
            log.warning("Ollama failed: %s", error)
            return None
        return {name: value.strip() or None for name, value in fields.model_dump().items()}
