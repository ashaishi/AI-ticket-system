from pydantic import BaseModel
from typing import Optional


class Ticket(BaseModel):
    customer_id: Optional[str] = None
    transaction_id: Optional[str] = None
    transaction_date_time: Optional[str] = None
    description: str