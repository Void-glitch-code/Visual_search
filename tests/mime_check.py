import requests

with open("tests/test.png", "rb") as image:
    response = requests.post(
        "http://127.0.0.1:8000/api/v1/search",
        files={
            "file": ("test.png", image, "image/jpeg")
        }
    )

print("Status:", response.status_code)
print(response.json())