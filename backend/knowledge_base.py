knowledge_base = [
    {
        "error_code": "ERR-101",
        "category": "Payment",
        "issue": "Insufficient Balance",
        "resolution": "Ensure sufficient balance and retry the payment.",
        "required_information": [
            "customer_id",
            "transaction_id",
            "transaction_date_time"
        ]
    },
    {
        "error_code": "ERR-202",
        "category": "Authentication",
        "issue": "Authentication Failed",
        "resolution": "Verify the credentials and retry the operation.",
        "required_information": [
            "customer_id",
            "transaction_id",
            "transaction_date_time"
        ]
    },
    {
        "error_code": "ERR-303",
        "category": "Service",
        "issue": "Service Temporarily Unavailable",
        "resolution": "Wait for the service to become available and retry.",
        "required_information": [
            "customer_id",
            "transaction_id",
            "transaction_date_time",
            "error_message"
        ]
    }
]