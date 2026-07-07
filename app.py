'''This program works only if the vicram tool is working as well '''
from flask import Flask, render_template, request
import os
import requests
from bs4 import BeautifulSoup
from urllib.parse import urljoin, urlparse
import re
import cv2
import numpy as np
from scipy.stats import entropy
import requests
import json

import shutil  # for removing directories

app = Flask(__name__)


def is_valid_url(url):
    # Add https:// if the URL starts with www.
    if url.startswith("www."):
        url = "https://" + url

    # Regular expression to validate an HTTPS URL
    pattern = re.compile(
        r'^(https:\/\/)'  # URL should start with https://
        r'([a-zA-Z0-9_-]+\.)+[a-zA-Z]{2,6}'  # Domain name
        r'(\/[a-zA-Z0-9&%_./-~-]*)?$'  # Resource path (optional)
    )
    return re.match(pattern, url) is not None, url


def download_images(url, folder_path):
    # Fetch the webpage
    try:
        response = requests.get(url, timeout=10)
        if response.status_code != 200:
            print("Failed to fetch the webpage")
            return
    except Exception as e:
        print(f"Error fetching webpage: {e}")
        return

    # Parse HTML content
    soup = BeautifulSoup(response.content, 'html.parser')

    # Find all image tags and figure tags
    img_tags = soup.find_all('img')
    figure_tags = soup.find_all('figure')

    # Combine img_tags and figure_tags
    all_img_tags = img_tags + [tag.find('img') for tag in figure_tags if tag.find('img')]

    # Create folder to store images
    os.makedirs(folder_path, exist_ok=True)

    # Download each image
    for img_tag in all_img_tags:
        if img_tag and img_tag.get('src'):
            try:
                # Construct absolute URL if relative URL is given
                img_url = urljoin(url, img_tag['src'])

                # Extract image filename
                img_filename = os.path.basename(urlparse(img_url).path)

                # Skip if filename is empty or invalid
                if not img_filename or img_filename == '':
                    img_filename = f"image_{hash(img_url)}.jpg"

                # Download image
                img_path = os.path.join(folder_path, img_filename)
                img_response = requests.get(img_url, timeout=10)

                # Only save if response is successful and has content
                if img_response.status_code == 200 and len(img_response.content) > 0:
                    with open(img_path, 'wb') as img_file:
                        img_file.write(img_response.content)
                    print(f"Downloaded: {img_path}")
                else:
                    print(f"Skipped (invalid response): {img_url}")

            except Exception as e:
                print(f"Error downloading image {img_url}: {e}")
                continue


def get_webpage_text(url):
    try:
        response = requests.get(url, timeout=10)
        response.raise_for_status()
        soup = BeautifulSoup(response.text, 'html.parser')
        # Extract text from HTML content
        return ' '.join(soup.stripped_strings)
    except Exception as e:
        print(f"Error fetching webpage text: {e}")
        return ""


def calculate_gunning_fog(text):
    total_words = len(re.findall(r'\b\w+\b', text))
    total_sentences = text.count('.') + text.count('!') + text.count('?')
    if total_words == 0 or total_sentences == 0:
        return 0.0
    asl = total_words / total_sentences

    complex_words = [word for word in re.findall(r'\b\w+\b', text) if len(re.findall(r'[aeiouyAEIOUY]{1,2}', word)) > 2]
    complex_word_count = len(complex_words)

    complex_percentage = (complex_word_count / total_words) * 100

    gunning_fog_index = 0.4 * (asl + complex_percentage)

    return gunning_fog_index


def count_words(text):
    """Count the total number of words in the text"""
    words = re.findall(r'\b\w+\b', text)
    return len(words)


def count_blobs(image_path):
    # Load the image
    image = cv2.imread(image_path)

    # Check if the image was loaded successfully
    if image is None:
        print(f"Warning: Failed to load image for blob counting: {image_path}")
        return 0  # Return 0 blobs if image cannot be loaded

    # Convert the image to grayscale
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Apply a binary threshold to the image
    _, binary = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)

    # Invert the image if blobs are white on a black background
    binary = cv2.bitwise_not(binary)

    # Find connected components
    num_labels, labels_im = cv2.connectedComponents(binary)

    # Subtract 1 to not count the background label
    blob_count = num_labels - 1

    return blob_count


'''Checking the downloaded images and selecting the extensions with png, jpg, webp'''


def load_images_from_folder(folder):
    images = {}
    if not os.path.exists(folder):
        return images

    for filename in os.listdir(folder):
        try:
            extension = filename.split(".")[-1].lower()
            if extension in ["jpg", "jpeg", "png", "webp"]:
                img_path = os.path.join(folder, filename)
                if os.path.isfile(img_path) and os.path.getsize(img_path) > 0:
                    # Verify the file can be read by OpenCV
                    test_img = cv2.imread(img_path)
                    if test_img is not None:
                        webpage = os.path.basename(folder)
                        images[webpage + "£" + filename] = img_path
                    else:
                        print(f"Skipping invalid image file: {filename}")
        except Exception as e:
            print(f"Error processing {filename}: {e}")
            continue
    return images


def image_entropy(image_path):
    '''print(image_path,":")'''
    # Open the image using OpenCV
    img = cv2.imread(image_path)

    # Check if the image was loaded successfully
    if img is None:
        print(f"Failed to load image: {image_path}")
        return None, None, None, None

    # Convert the image to grayscale
    img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Flatten the 2D array into 1D arrays for each color channel
    r = img[:, :, 2].flatten()
    g = img[:, :, 1].flatten()
    b = img[:, :, 0].flatten()

    # Gray channel modifications
    flattened_gray_array = img_gray.flatten()

    histogram_gray, _ = np.histogram(flattened_gray_array, bins=256, range=(0, 256))

    # Normalize the histogram to get probabilities
    probabilities_gray = histogram_gray / np.sum(histogram_gray)

    # Calculate the entropy for grayscale image
    entropy_gray = entropy(probabilities_gray, base=2)

    # Calculate the histogram of pixel values for each color channel
    histogram_r, _ = np.histogram(r, bins=256, range=(0, 256))
    histogram_g, _ = np.histogram(g, bins=256, range=(0, 256))
    histogram_b, _ = np.histogram(b, bins=256, range=(0, 256))

    # Normalize the histograms to get probabilities
    probabilities_r = histogram_r / np.sum(histogram_r)
    probabilities_g = histogram_g / np.sum(histogram_g)
    probabilities_b = histogram_b / np.sum(histogram_b)

    # Calculate the entropy for each color channel
    entropy_r = entropy(probabilities_r, base=2)
    entropy_g = entropy(probabilities_g, base=2)
    entropy_b = entropy(probabilities_b, base=2)

    return entropy_r, entropy_g, entropy_b, entropy_gray


def load_images_from_folder_Entropy(folder):
    print("-------------------------------------------")
    list_red = []
    list_green = []
    list_blue = []
    list_grey = []

    if not os.path.exists(folder):
        print(f"Warning: Folder {folder} does not exist")
        return 0.0, 0.0, 0.0, 0.0

    for filename in os.listdir(folder):
        try:
            extension = filename.split(".")[-1].lower()
            if extension in ["jpg", "jpeg", "png", "webp"]:
                image_path = os.path.join(folder, filename)

                # Check if file exists and has size
                if not os.path.isfile(image_path) or os.path.getsize(image_path) == 0:
                    print(f"Skipping empty or invalid file: {filename}")
                    continue

                entropy_r, entropy_g, entropy_b, entropy_gray = image_entropy(image_path)
                if entropy_r is not None:
                    list_red.append(entropy_r)
                    list_green.append(entropy_g)
                    list_blue.append(entropy_b)
                    list_grey.append(entropy_gray)
        except Exception as e:
            print(f"Error processing {filename} for entropy: {e}")
            continue

    if len(list_grey) == 0:
        print("No valid images found for entropy calculation")
        return 0.0, 0.0, 0.0, 0.0

    print("Average grey entropy: " + str(sum(list_grey) / len(list_grey)))
    print("Average red entropy: " + str(sum(list_red) / len(list_red)))
    print("Average green entropy: " + str(sum(list_green) / len(list_green)))
    print("Average blue entropy: " + str(sum(list_blue) / len(list_blue)))
    grey_entropy = sum(list_grey) / len(list_grey)
    red_entropy = sum(list_red) / len(list_red)
    green_entropy = sum(list_green) / len(list_green)
    blue_entropy = sum(list_blue) / len(list_blue)
    print("-------------------------------------------")
    return grey_entropy, red_entropy, green_entropy, blue_entropy


node_number = 0


def crawler(json_file):  # This is for calculating the leaf numbers in the JSON tree
    global node_number
    node_number = node_number + 1
    if type(json_file) is list:
        print(json_file)
        for nodes in json_file:
            # print(nodes["children"])
            crawler(nodes["children"])


    else:
        print(json_file["name"])
        while json_file["children"]:
            # print(json_file["children"])
            crawler(json_file["children"])
            if json_file["children"]:
                break
            # print(nodes)
        if json_file["name"] is "VB.1":
            return


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/calculate', methods=['POST', 'GET'])
def calculate():
    global node_number  # Reset node_number for each calculation
    node_number = 0

    if request.method == 'GET':  # the webpage is not given, directly takes us to first page
        return render_template('index.html')
    if request.method == 'POST':
        url = request.form['url']
        is_valid, url = is_valid_url(url)
        if not is_valid:
            error_message = "Invalid URL! Please enter a proper URL in HTTPS or www format. \n Example: 'www.google.com'"
            return render_template('index.html', error=error_message)

        # Example usage:
        # Specify the URL of the webpage and the folder to save images
        '''webpage_url = "https://www.grammarly.com"'''
        webpage_url = url
        images_folder = "downloaded_images"
        download_images(webpage_url, images_folder)  # downloads images from a webpage url

        '''Calculating gunning fog index of webpage'''
        webpage_text = get_webpage_text(webpage_url)

        gunning_fog_index = calculate_gunning_fog(webpage_text)
        print(f"Gunning Fog Index for {webpage_url}: {gunning_fog_index:.2f}")

        '''Word Number Calculation'''
        word_number = count_words(webpage_text)
        print(f"Word Number: {word_number}")

        '''loading images to a dict from folder'''
        image_dict = load_images_from_folder("downloaded_images")

        '''average blob numbers'''
        image_list_blobs = []

        for key in image_dict:
            blob_numbers = count_blobs(image_dict[key])
            image_list_blobs.append(blob_numbers)
        if len(image_list_blobs) == 0:
            avg_blob = 0.0
        else:
            avg_blob = sum(image_list_blobs) / len(image_list_blobs)

        print("average blob = ", avg_blob)

        '''Average Entropy numbers'''
        avg_grey_entropy, avg_red_entropy, avg_green_entropy, avg_blue_entropy = load_images_from_folder_Entropy(
            "downloaded_images")

        '''JSON tree formation'''
        # Call the vicram's endpoint for json tree formation then download it to json_tree folder
        vicram_url = "https://role-detection-api-deploy.vercel.app/"

        vicram_data = {
            'url': webpage_url,
            'width': 1920,
            'height': 1080,
            'agent': 'Mozilla/5.0 (Windows NT 6.1; WOW64; rv:27.0) Gecko/20100101 Firefox/27.0',
            'explainRoles': False  # Boolean value , not a string
        }

        try:
            response = requests.post(
                vicram_url,
                json=vicram_data,
                headers={'Content-Type': 'application/json'},
                timeout=30  # 30 second timeout
            )
            response.raise_for_status()  # Catch http errors
            response_json = response.json()
            print("Vicram API response received successfully")
        except requests.exceptions.RequestException as e:
            print(f"Vicram API error: {e}")
            # Fallback
            response_json = {"result": {"name": "fallback-root", "children": [], "xpath": "/"}}
        except ValueError as e:
            print(f"JSON parse error: {e}")
            response_json = {"result": {"name": "fallback-root", "children": [], "xpath": "/"}}

        print(response_json)

        # Save the JSON tree
        os.makedirs('json_tree', exist_ok=True)
        with open('json_tree/tree.json', 'w') as f:
            json.dump(response_json, f, indent=4)

        '''JSON tree numbers for leaf numbers and 5 level leaf numbers'''
        file_path_JSON = 'json_tree/tree.json'

        # Open the JSON file and load its contents into a Python variable
        with open(file_path_JSON, 'r') as file:
            data = json.load(file)

        # leaf numbers
        crawler(data["result"])
        leaf_numbers = node_number
        print(f"Leaf Numbers: {leaf_numbers}")

        # 5 level leaf numbers
        '''we will get the names and xpaths for each children of level 5 and those which finishes before level 5. Example giving: if the tree is finished at level 3 and does not have a child, we get that tree as well '''
        children_name = []
        children_xpath = []

        '''if children =[] and level is not 5 then get that xpath and name'''

        for secondlevel in range(0, len(data["result"]["children"])):
            # print(data["result"]["children"][secondlevel])
            if not data["result"]["children"][secondlevel]["children"]:
                print(data["result"]["children"][secondlevel]["name"], " + ",
                      data["result"]["children"][secondlevel]["xpath"])
                children_name.append(data["result"]["children"][secondlevel]["name"])
                children_xpath.append(data["result"]["children"][secondlevel]["xpath"])
            for thirdlevel in range(0, len(data["result"]["children"][secondlevel]["children"])):
                # print(data["result"]["children"][secondlevel]["children"][thirdlevel]["name"])
                if not data["result"]["children"][secondlevel]["children"][thirdlevel]["children"]:
                    print(data["result"]["children"][secondlevel]["children"][thirdlevel]["name"], " + ",
                          data["result"]["children"][secondlevel]["children"][thirdlevel]["xpath"])
                    children_name.append(data["result"]["children"][secondlevel]["children"][thirdlevel]["name"])
                    children_xpath.append(data["result"]["children"][secondlevel]["children"][thirdlevel]["xpath"])
                for fourthlevel in range(0, len(
                        data["result"]["children"][secondlevel]["children"][thirdlevel]["children"])):
                    # print(data["result"]["children"][secondlevel]["children"][thirdlevel]["children"][fourthlevel]["name"])
                    if not data["result"]["children"][secondlevel]["children"][thirdlevel]["children"][fourthlevel][
                        "children"]:
                        print(data["result"]["children"][secondlevel]["children"][thirdlevel]["children"][fourthlevel][
                                  "name"], " + ",
                              data["result"]["children"][secondlevel]["children"][thirdlevel]["children"][fourthlevel][
                                  "xpath"])
                        children_name.append(
                            data["result"]["children"][secondlevel]["children"][thirdlevel]["children"][fourthlevel][
                                "name"])
                        children_xpath.append(
                            data["result"]["children"][secondlevel]["children"][thirdlevel]["children"][fourthlevel][
                                "xpath"])
                    for fifthlevel in range(0, len(
                            data["result"]["children"][secondlevel]["children"][thirdlevel]["children"][fourthlevel][
                                "children"])):
                        print(data["result"]["children"][secondlevel]["children"][thirdlevel]["children"][fourthlevel][
                                  "children"][fifthlevel]["name"], " + ",
                              data["result"]["children"][secondlevel]["children"][thirdlevel]["children"][fourthlevel][
                                  "children"][fifthlevel]["xpath"])
                        children_name.append(
                            data["result"]["children"][secondlevel]["children"][thirdlevel]["children"][fourthlevel][
                                "children"][fifthlevel]["name"])
                        children_xpath.append(
                            data["result"]["children"][secondlevel]["children"][thirdlevel]["children"][fourthlevel][
                                "children"][fifthlevel]["xpath"])

        level5_leaf_numbers = len(children_name)
        print(f"5-Level Leaf Numbers: {level5_leaf_numbers}")

        '''Score Calculation Formula - Updated with all features'''
        score = (3.2767
                 - (0.0359 * gunning_fog_index)
                 + (0.0031 * avg_blob)
                 - (2.1033 * avg_grey_entropy)
                 + (2.7937 * avg_red_entropy)
                 + (2.0319 * avg_green_entropy)
                 - (2.6872 * avg_blue_entropy)
                 + (0.0016 * leaf_numbers)
                 + (0.0098 * level5_leaf_numbers)
                 + (0.0003 * word_number))

        print(f"Final Score: {score:.4f}")
        print(f"  - Gunning Fog Index: {gunning_fog_index:.2f}")
        print(f"  - Average Blob: {avg_blob:.2f}")
        print(f"  - Grey Entropy: {avg_grey_entropy:.4f}")
        print(f"  - Red Entropy: {avg_red_entropy:.4f}")
        print(f"  - Green Entropy: {avg_green_entropy:.4f}")
        print(f"  - Blue Entropy: {avg_blue_entropy:.4f}")
        print(f"  - Leaf Numbers: {leaf_numbers}")
        print(f"  - 5-Level Leaf Numbers: {level5_leaf_numbers}")
        print(f"  - Word Number: {word_number}")

        # Cleanup - remove downloaded images folder if it exists
        if os.path.exists('downloaded_images'):
            shutil.rmtree('downloaded_images')

        if score > 5:
            color = True
        elif score <= 5:
            color = False
        return render_template('result.html', score=score, url=webpage_url, color=color)
    else:
        return 'Invalid request method'


if __name__ == '__main__':
    app.run(debug=True)