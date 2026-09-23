import matplotlib.pyplot as plt
import numpy as np
import matplotlib.animation as animation
import os
from PIL import Image
from hash_methods import RESULT_THRESHOLDS, AMOUNT_OF_IMAGES
import json
from tqdm import tqdm
from Utilities import extract_number

class General_accuracy():
    def __init__(self, hash_objects, folders_to_hash, cache=False, distortion_techniques=None):
        self.hash_objects = hash_objects
        self.folders_to_hash = folders_to_hash
        self.cache = cache
        self.distortion_techniques = distortion_techniques or []
        with open("Settings.json") as file:
            settings = json.load(file)
        self.databases_path = os.path.join(settings["working_directory"], "databases")
        self.distortion_name_dict = settings["distortion_name_dict"]
        if self.cache:
            self.load_cache(os.path.join(settings["working_directory"], "cache"))
        

    def execute(self, result_folder):
        total = len(self.folders_to_hash) * len(self.hash_objects)
        progress_bar = tqdm(total=total, leave=False)
        for folder, folder_path in self.folders_to_hash.items():
            for hash_object in self.hash_objects:
                progress_bar.set_description(f"General_accuracy: {folder} with {hash_object.__class__.__name__}")
                self.current_hash_object = hash_object
                thresholds = RESULT_THRESHOLDS["general_accuracy"][hash_object.__class__.__name__]
  

                # Initialize figure and axes outside the animation function
                self.fig, self.ax = plt.subplots(figsize=(10, 6))
                self.fig.subplots_adjust(left= 0.2,right=0.72)
                for spine in self.ax.spines.values():
                    spine.set_visible(False)

                def init():
                    self.ax.clear()
                    self.ax.set_title(f"Initializing...")
                    return self.fig
                
                data_dict = self.get_data(thresholds, folder, folder_path)

                def animate(i):
                    # Clear the axes for the new plot
                    self.ax.clear()
                    # Generate new data
                    data = {}
                    for key, value in data_dict.items():
                        data[key] = value[thresholds[i]]
                      # Plot the new data
                    self.create_horizontal_bar_chart(data, f"General Accuracy of {hash_object.__class__.__name__} at Similarity {thresholds[i]} on {folder}")
                
                # Create the animation
                ani = animation.FuncAnimation(self.fig, animate, frames=len(thresholds), init_func=init, repeat=False)
                # create folder for the hash object
                os.makedirs(os.path.join(result_folder, hash_object.__class__.__name__), exist_ok=True)
                path  = os.path.join(result_folder, hash_object.__class__.__name__, "general_accuracy.html")
                ani.save(filename=path, writer="html")
                progress_bar.update(1)

    def create_horizontal_bar_chart(self, data, plot_title):
        labels = list(data.keys())
        y_pos = np.arange(len(labels))
        green_data = [values[0] for values in data.values()]
        orange_data = [values[1] for values in data.values()]
        red_data = [values[2] for values in data.values()]
        colors = ['green', 'orange', 'red']

        self.ax.barh(y_pos, green_data, color=colors[0], edgecolor='black', label='Only Original')
        self.ax.barh(y_pos, orange_data, left=green_data, color=colors[1], edgecolor='black', label='Original + Extra')
        self.ax.barh(y_pos, red_data, left=[i+j for i, j in zip(green_data, orange_data)], color=colors[2], edgecolor='black', label='Original Not Found')

        self.ax.set_yticks(y_pos)
        self.ax.set_yticklabels(labels)
        self.ax.set_xlabel("Images")
        self.ax.set_title(plot_title)
        self.ax.legend(loc='center right', bbox_to_anchor=(1.4, 0.5), frameon=False, title='Resulting matches')

    def get_data(self, thresholds, folder, folder_path):
        data = {}
        should_be_found = folder in self.current_hash_object.databases
        max_images = AMOUNT_OF_IMAGES[self.current_hash_object.__class__.__name__]
        distortion_folders = [
            distortion_folder
            for distortion_folder in os.listdir(folder_path)
            if os.path.isdir(os.path.join(folder_path, distortion_folder))
            and (len(self.distortion_techniques) == 0 or distortion_folder in self.distortion_techniques)
        ]
        total_images = sum(
            self.count_processable_files(os.path.join(folder_path, distortion_folder), max_images)
            for distortion_folder in distortion_folders
        )
        progress_bar = tqdm(total=total_images, desc=f"General_accuracy: {folder} with {self.current_hash_object.__class__.__name__} Processing Images", leave= False)            
        for distortion_folder in distortion_folders:
            counter = max_images
            current_scores = {}
            for threshold in thresholds:
                current_scores[threshold] = [0, 0, 0]

            distortion_folder_path = os.path.join(folder_path, distortion_folder)
            # get the amount of images in the folder
            folder_count = len(os.listdir(distortion_folder_path))
            file_list = [
                file
                for file in os.listdir(distortion_folder_path)
                if os.path.isfile(os.path.join(distortion_folder_path, file))
            ]
            if self.cache:
                file_list = sorted(file_list, key=lambda file: extract_number(file, ".*" + "-", "-" + self.distortion_name_dict[distortion_folder.split('-')[0]], ".*"))

            imgs = {}
            for file in file_list:
                if self.cache:
                    key = file.split("-")[0]
                    if key not in imgs.keys():
                        imgs[key] = []

                    imgs[key].append(int(extract_number(file, key + "-", "-" + self.distortion_name_dict[distortion_folder.split('-')[0]], ".*")))
                else:
                    key = file.split("-")[0] + ":" + file.split("-")[1]
                    imgs[key] = Image.open(os.path.join(distortion_folder_path, file))

                if len(imgs[key]) == 100 if self.cache else len(imgs.keys()) == 100:
                    if self.cache:
                        for key, value in imgs.items():
                            imgs[key] = np.array(value)
                        similarities = self.current_hash_object.get_similar_images(imgs, self.cache_dict[folder][distortion_folder])
                        current_scores = self.get_accuracy_triplet_from_matrix(imgs, similarities, thresholds, should_be_found, current_scores)
                    else:
                        similarities = self.current_hash_object.get_similar_images(imgs, thresholds)
                        current_scores = self.get_accuracy_triplet(similarities, should_be_found, current_scores )
                    imgs = {}
                progress_bar.update(1)
                if counter == 1:
                    break
                counter -= 1

            if(len(imgs.keys()) > 0):
                if self.cache:
                    for key, value in imgs.items():
                        imgs[key] = np.array(value)
                    similarities = self.current_hash_object.get_similar_images(imgs, self.cache_dict[folder][distortion_folder])
                    current_scores = self.get_accuracy_triplet_from_matrix(imgs, similarities, thresholds, should_be_found, current_scores)
                else:
                    similarities = self.current_hash_object.get_similar_images(imgs, thresholds)
                    current_scores = self.get_accuracy_triplet(similarities, should_be_found, current_scores )
            data[distortion_folder] = current_scores
        progress_bar.close()
        return data

    def count_processable_files(self, folder_path, max_images):
        file_count = sum(
            1
            for file in os.listdir(folder_path)
            if os.path.isfile(os.path.join(folder_path, file))
        )
        if max_images == -1:
            return file_count
        return min(file_count, max_images)

    def load_cache(self, cache_folder):
        self.cache_dict = {}
        for folder in os.listdir(cache_folder):
            folder_path = os.path.join(cache_folder, folder)
            if not os.path.isdir(folder_path):
                continue
            self.cache_dict[folder] = {}
            for distortion in os.listdir(folder_path):
                distortion_path = os.path.join(folder_path, distortion)
                if not os.path.isdir(distortion_path):
                    continue
                self.cache_dict[folder][distortion] = distortion_path

    def get_accuracy_triplet_from_matrix(self, imgs, similarities, thresholds, should_be_found, current_scores):
        for _, nrs in imgs.items():
            for threshold in thresholds:
                current_mask = similarities >= threshold
                for i, nr in enumerate(nrs):
                    row_matches = int(np.sum(current_mask[i]))
                    if should_be_found:
                        if current_mask[i, nr]:
                            if row_matches > 1:
                                current_scores[threshold][1] += 1
                            else:
                                current_scores[threshold][0] += 1
                        else:
                            current_scores[threshold][2] += 1
                    else:
                        if row_matches > 0:
                            current_scores[threshold][2] += 1
                        else:
                            current_scores[threshold][0] += 1
        return current_scores
    
    def get_accuracy_triplet(self, similarities, should_be_found, current_scores):      
        for key, value1 in similarities.items():
            for threshold, value in value1.items():
                if should_be_found:
                    if key.split(":")[0] not in value.keys():
                        current_scores[threshold][2] += 1
                    elif int(key.split(":")[1]) not in value[key.split(":")[0]]:
                        current_scores[threshold][2] += 1
                    elif len(value[key.split(":")[0]]) > 1:
                        current_scores[threshold][1] += 1
                    else:
                        current_scores[threshold][0] += 1
                else:
                    if len(value.keys()) > 0:
                        current_scores[threshold][2] += 1
                    else:
                        current_scores[threshold][0] += 1
        return current_scores
    




    

