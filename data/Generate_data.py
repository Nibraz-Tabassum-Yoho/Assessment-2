import pandas as pd
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent
DATA_DIR.mkdir(exist_ok=True)

tickets = [
    ("I was charged twice for my subscription", "Billing"),
    ("My refund has not arrived", "Billing"),
    ("Invoice contains an incorrect amount", "Billing"),
    ("Please send my payment receipt", "Billing"),
    ("I need to update my billing address", "Billing"),
    ("My card was charged after cancellation", "Billing"),
    ("The subscription renewal fee is incorrect", "Billing"),
    ("I cannot find the tax amount on my invoice", "Billing"),
    ("Please reverse the duplicate payment", "Billing"),
    ("I want to change my payment method", "Billing"),
    ("Payment failed but money was deducted", "Billing"),
    ("Please send last month's invoice", "Billing"),
    ("There is an extra charge on my account", "Billing"),

    ("Application crashes when I open dashboard", "Technical"),
    ("Server error while uploading documents", "Technical"),
    ("Website is loading very slowly", "Technical"),
    ("Mobile app cannot connect to server", "Technical"),
    ("Export button is not downloading reports", "Technical"),
    ("Notifications stopped working", "Technical"),
    ("Error while saving profile changes", "Technical"),
    ("Dashboard chart displays incorrect values", "Technical"),
    ("API returns a timeout error", "Technical"),
    ("I cannot attach files to support ticket", "Technical"),
    ("Search page freezes when I enter a query", "Technical"),
    ("Browser displays a blank page", "Technical"),
    ("Application is not syncing data", "Technical"),

    ("I forgot my password", "Account"),
    ("Please unlock my account", "Account"),
    ("I want to change my registered email", "Account"),
    ("How do I enable two factor authentication", "Account"),
    ("My account has been deactivated", "Account"),
    ("I need to update my phone number", "Account"),
    ("Please delete my old account", "Account"),
    ("My verification code has expired", "Account"),
    ("How can I change my profile name", "Account"),
    ("I want to invite a new team member", "Account"),
    ("Please help me recover my account", "Account"),
    ("I want to change my username", "Account")
]

df = pd.DataFrame(tickets, columns=["text", "category"])

# 5 duplicate records
duplicates = df.iloc[[0, 4, 14, 27, 34]]
df = pd.concat([df, duplicates], ignore_index=True)

# 3 missing records
missing_records = pd.DataFrame([
    {"text": None, "category": "Billing"},
    {"text": "Application keeps disconnecting", "category": None},
    {"text": "Please update profile details", "category": ""}
])

df = pd.concat([df, missing_records], ignore_index=True)

# Inconsistent category casing
df.loc[2, "category"] = "BILLING"
df.loc[8, "category"] = "billing"
df.loc[15, "category"] = "TECHNICAL"
df.loc[22, "category"] = "technical"
df.loc[29, "category"] = "ACCOUNT"

df.to_csv(DATA_DIR / "tickets_raw.csv", index=False)

print("Dataset generated successfully!")
print("Total rows:", len(df))
