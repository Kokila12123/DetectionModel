import requests
import urllib3
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

url = "https://127.0.0.1:5000/detect"
files = {'image': open('dataset/processed/images/test/000000_jpg.rf.d63f280021dbe6bf447fa7848040a8a4.jpg', 'rb')}
data = {
    'roi_top': 0.35,
    'roi_bottom': 1.0,
    'conf': 0.25
}

try:
    r = requests.post(url, files=files, data=data, verify=False)
    print("Status Code:", r.status_code)
    print("Response:", r.text)
except Exception as e:
    print("Request failed:", e)
