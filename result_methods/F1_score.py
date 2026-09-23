import concurrent.futures
import copy
import csv
import json
import os

import numpy as np
from tqdm import tqdm

from hash_methods import RESULT_THRESHOLDS, AMOUNT_OF_IMAGES, AMOUNT_OF_THREADS
from Utilities import extract_number


class F1_score():
    """Sweeps thresholds and reports precision/recall/F1 per distortion and overall."""

    def __init__(self, hash_objects, folders_to_hash, cache, distortion_techniques):
        self.hash_objects = hash_objects
        self.folders_to_hash = folders_to_hash
        self.distortion_techniques = distortion_techniques
        with open("Settings.json") as file:
            settings = json.load(file)
        self.distortion_name_dict = settings["distortion_name_dict"]
        self.databases_path = os.path.join(settings["working_directory"], "databases")
        self.cache = cache
        if self.cache:
            self.load_cache(os.path.join(settings["working_directory"], "cache"))

    def execute(self, result_folder):
        self.result_folder = result_folder
        results = {}
        for folder, folder_path in self.folders_to_hash.items():
            for hash_object in self.hash_objects:
                threads = []
                with concurrent.futures.ThreadPoolExecutor(
                    max_workers=AMOUNT_OF_THREADS[hash_object.__class__.__name__]
                ) as executor:
                    for distortion_folder in sorted(os.listdir(folder_path)):
                        if len(self.distortion_techniques) != 0 and distortion_folder not in self.distortion_techniques:
                            continue
                        if not os.path.isdir(os.path.join(folder_path, distortion_folder)):
                            continue

                        results.setdefault(distortion_folder, {})
                        thresholds = RESULT_THRESHOLDS["optimal_threshold"][hash_object.__class__.__name__]
                        threads.append([
                            distortion_folder,
                            hash_object.__class__.__name__,
                            executor.submit(
                                self.get_rates,
                                thresholds,
                                folder,
                                os.path.join(folder_path, distortion_folder),
                                distortion_folder,
                                copy.deepcopy(hash_object),
                            ),
                        ])

                    for thread in threads:
                        rates = thread[2].result()
                        if thread[1] not in results[thread[0]]:
                            results[thread[0]][thread[1]] = rates
                        else:
                            results[thread[0]][thread[1]] = self.combine_results(results[thread[0]][thread[1]], rates)

        metrics = self.calculate_metrics(results)
        best_per_distortion = self.best_thresholds(metrics)
        overall = self.calculate_metrics({"overall": self.aggregate_over_distortions(results)})
        best_overall = self.best_thresholds(overall)["overall"]

        with open(os.path.join(result_folder, "f1_confusion_counts.json"), 'w') as file:
            json.dump(self.convert_for_json(results), file)
        with open(os.path.join(result_folder, "f1_metrics.json"), 'w') as file:
            json.dump(self.convert_for_json(metrics), file)
        with open(os.path.join(result_folder, "f1_best_per_distortion.json"), 'w') as file:
            json.dump(self.convert_for_json(best_per_distortion), file)
        with open(os.path.join(result_folder, "f1_best_overall.json"), 'w') as file:
            json.dump(self.convert_for_json(best_overall), file)

        self.write_summary_csv(best_per_distortion, best_overall, result_folder)

    def calculate_metrics(self, results):
        metrics = {}
        for distortion, per_hash in results.items():
            metrics[distortion] = {}
            for hash_name, per_threshold in per_hash.items():
                metrics[distortion][hash_name] = {}
                for threshold, (tp, fp, tn, fn) in per_threshold.items():
                    precision = tp / (tp + fp) if tp + fp else 0.0
                    recall = tp / (tp + fn) if tp + fn else 0.0
                    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
                    accuracy = (tp + tn) / (tp + fp + tn + fn) if tp + fp + tn + fn else 0.0
                    metrics[distortion][hash_name][threshold] = {
                        "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn),
                        "precision": precision, "recall": recall, "f1": f1, "accuracy": accuracy,
                    }
        return metrics

    def best_thresholds(self, metrics):
        best = {}
        for distortion, per_hash in metrics.items():
            best[distortion] = {}
            for hash_name, per_threshold in per_hash.items():
                best_threshold, best_values = max(
                    per_threshold.items(), key=lambda item: (item[1]["f1"], item[1]["precision"])
                )
                best[distortion][hash_name] = {"threshold": best_threshold, **best_values}
        return best

    def aggregate_over_distortions(self, results):
        aggregated = {}
        for per_hash in results.values():
            for hash_name, per_threshold in per_hash.items():
                if hash_name not in aggregated:
                    aggregated[hash_name] = copy.deepcopy(per_threshold)
                else:
                    aggregated[hash_name] = self.combine_results(aggregated[hash_name], per_threshold)
        return aggregated

    def write_summary_csv(self, best_per_distortion, best_overall, result_folder):
        with open(os.path.join(result_folder, "f1_summary.csv"), 'w', newline='') as file:
            writer = csv.writer(file)
            writer.writerow(["distortion", "hash_method", "threshold", "precision", "recall", "f1", "accuracy",
                             "tp", "fp", "tn", "fn"])
            for distortion in sorted(best_per_distortion):
                for hash_name, values in sorted(best_per_distortion[distortion].items()):
                    writer.writerow([
                        distortion, hash_name, values["threshold"],
                        f"{values['precision']:.6f}", f"{values['recall']:.6f}",
                        f"{values['f1']:.6f}", f"{values['accuracy']:.6f}",
                        values["tp"], values["fp"], values["tn"], values["fn"],
                    ])
            for hash_name, values in sorted(best_overall.items()):
                writer.writerow([
                    "ALL", hash_name, values["threshold"],
                    f"{values['precision']:.6f}", f"{values['recall']:.6f}",
                    f"{values['f1']:.6f}", f"{values['accuracy']:.6f}",
                    values["tp"], values["fp"], values["tn"], values["fn"],
                ])

    def get_rates(self, thresholds, folder, folder_path, distortion, current_hash_object):
        current_score = {threshold: [0, 0, 0, 0] for threshold in thresholds}
        should_be_found = folder in current_hash_object.databases
        file_list = sorted(
            os.listdir(folder_path),
            key=lambda file: extract_number(file, ".*" + "-", "-" + self.distortion_name_dict[distortion.split('-')[0]], ".*"),
        )

        counter = AMOUNT_OF_IMAGES[current_hash_object.__class__.__name__]
        cache_path = self.cache_dict[folder][distortion] if self.cache else None
        imgs = {}

        for file in tqdm(file_list, desc=f"F1: {folder} with {distortion}", leave=False):
            key = file.split("-")[0]
            if key not in imgs:
                imgs[key] = []
            imgs[key].append(
                int(extract_number(file, key + "-", "-" + self.distortion_name_dict[distortion.split('-')[0]], ".*"))
            )
            if len(imgs[key]) == 100:
                current_score = self.score_batch(imgs, thresholds, should_be_found, current_score,
                                                 current_hash_object, cache_path)
                imgs = {}
            if counter == 1:
                break
            counter -= 1

        if len(imgs) > 0:
            current_score = self.score_batch(imgs, thresholds, should_be_found, current_score,
                                             current_hash_object, cache_path)
        return current_score

    def score_batch(self, imgs, thresholds, should_be_found, current_score, current_hash_object, cache_path):
        for key, value in imgs.items():
            imgs[key] = np.array(value)
        similarities = current_hash_object.get_similar_images(imgs, cache_path)
        return self.get_accuracies(imgs, similarities, thresholds, should_be_found, current_score)

    def get_accuracies(self, imgs, similarities, thresholds, should_be_found, current_score):
        for _, nrs in imgs.items():
            for threshold in thresholds:
                current_mask = similarities >= threshold
                for i, nr in enumerate(nrs):
                    if should_be_found:
                        if current_mask[i, nr]:
                            current_score[threshold][1] -= 1
                            current_score[threshold][0] += 1
                        else:
                            current_score[threshold][3] += 1
                    elif not np.any(current_mask[i]):
                        current_score[threshold][2] += 1
                current_score[threshold][1] += int(np.sum(current_mask))
        return current_score

    def load_cache(self, cache_folder):
        self.cache_dict = {}
        for folder in os.listdir(cache_folder):
            folder_path = os.path.join(cache_folder, folder)
            if not os.path.isdir(folder_path):
                continue
            self.cache_dict[folder] = {}
            for distortion in os.listdir(folder_path):
                distortion_path = os.path.join(folder_path, distortion)
                if os.path.isdir(distortion_path):
                    self.cache_dict[folder][distortion] = distortion_path

    def combine_results(self, result1, result2):
        return {
            key: [result1[key][i] + result2[key][i] for i in range(4)]
            for key in result1
        }

    def convert_for_json(self, data):
        if isinstance(data, dict):
            return {str(k): self.convert_for_json(v) for k, v in data.items()}
        if isinstance(data, list):
            return [self.convert_for_json(item) for item in data]
        if isinstance(data, (np.integer,)):
            return int(data)
        if isinstance(data, (np.floating,)):
            return float(data)
        return data
