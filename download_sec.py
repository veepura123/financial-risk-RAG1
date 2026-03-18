import requests
import os

headers = {"User-Agent": "chari veepura1234@gmail.com"}
CIK = "0000019617"  # JPMorgan Chase

# Get filings metadata
url = f"https://data.sec.gov/submissions/CIK{CIK}.json"
data = requests.get(url, headers=headers).json()

# Get latest 10-K
filings = data["filings"]["recent"]
for i, form in enumerate(filings["form"]):
    if form == "10-K":
        accession = filings["accessionNumber"][i].replace("-", "")
        primary_doc = filings["primaryDocument"][i]
        filing_url = f"https://www.sec.gov/Archives/edgar/data/{int(CIK)}/{accession}/{primary_doc}"
        break

# Download HTML
os.makedirs("data", exist_ok=True)
response = requests.get(filing_url, headers=headers)
with open("data/jpm_10k.html", "w", encoding="utf-8") as f:
    f.write(response.text)

print("Download complete:", "data/jpm_10k.html")