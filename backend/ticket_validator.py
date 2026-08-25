REQUIRED_FIELDS = [
    "customer_id",
    "transaction_id",
    "transaction_date_time"
]


def find_missing_fields(ticket):
    missing_fields = []

    for field in REQUIRED_FIELDS:
        value = getattr(ticket, field)

        if not value:
            missing_fields.append(field)

    return missing_fields