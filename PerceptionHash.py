import argparse
from hash_methods import HASH_METHODS
from result_methods import RESULT_METHODS
from Utilities import sanitize_experiment_name
import os
import json
from datetime import datetime
from tqdm import tqdm


class PerceptionHash:
    """Orchestrate a full perceptual-hash evaluation run.

    The class validates the requested hash methods and distortion folders, loads
    the corresponding pre-generated databases, executes the result generators, and
    writes the output into a timestamped results directory.
    """

    def __init__(self, source, input_folders, distortion_techniques, hashing_techniques, graphs, databases, cache=False, name=None):
        # Choose whether to load pre-generated distorted images or generate them in
        # a different workflow.
        self.source = source
        # Input datasets to evaluate, such as DISC21in and DISC21out.
        self.input_folders = input_folders
        # This is the set of distortion subfolders that will be evaluated.
        self.distortion_techniques = distortion_techniques
        # Hashing techniques to use, as they are registered in hash_methods.
        self.hashing_techniques = hashing_techniques
        # Result/report generators to execute.
        self.graphs = graphs
        # Databases to use as the reference set for matching.
        self.databases = databases
        # Whether cached feature vectors should be used when available.
        self.cache = cache
        # Timestamp used to isolate each experiment execution in the results folder.
        self.timestamp = datetime.now().strftime("%d_%m_%Y - %H_%M_%S")
        # Optional human readable label prefixed to the results folder.
        self.name = sanitize_experiment_name(name) if name else None
        self.run_name = f"{self.name} - {self.timestamp}" if self.name else self.timestamp

        with open("Settings.json") as file:
            self.settings = json.load(file)

        self.execute()

    def execute(self):
        print("------Executing PerceptionHash------")
        print("Source: " + self.source)
        print("Input folders: " + str(self.input_folders))
        print("Distortion techniques: " + str(self.distortion_techniques))
        print("Hashing techniques: " + str(self.hashing_techniques))
        print("Graphs: " + str(self.graphs))

        self.variable_check()
        # Resolve the distorted image folders to compare against the database.
        self.folders_to_hash = self.get_folders_to_hash()
        # Instantiate the selected hash algorithms with their configured database.
        self.hash_objects = self.get_hash_objects()
        self.generate_graphs()
        self.generate_report()

    def variable_check(self):
        """Validate the selected methods and ensure databases are present."""
        for technique in self.hashing_techniques:
            if technique not in HASH_METHODS.keys():
                raise Exception(f"Hashing method {technique} not found in hash_methods")
        for graph in self.graphs:
            if graph not in RESULT_METHODS.keys():
                raise Exception(f"Graph method {graph} not found in result_methods")

        # Each active hash method must have a matching database folder for the
        # chosen reference dataset.
        for database in self.databases:
            for technique in self.hashing_techniques:
                method_name = HASH_METHODS[technique].__name__
                if not os.path.exists(os.path.join(self.settings["working_directory"], "databases", database, method_name)):
                    raise Exception(f"Database for {method_name} not found in {database}")

    def get_folders_to_hash(self):
        """Resolve the directories containing distorted images to evaluate."""
        # In the current pipeline, the project loads already-generated distorted folders.
        if self.source != "load":
            return self.distorted_images()

        folders_to_hash = {}
        for folder in self.input_folders:
            if folder not in self.settings["input_directories"].keys():
                raise Exception(f"Input folder {folder} not found in Settings.json")

            distorted_folder = os.path.join(self.settings["distorted_directory"], folder)
            if not os.path.exists(distorted_folder):
                raise Exception(f"Distorted folder for {folder} not found")

            for technique in self.distortion_techniques:
                if not os.path.exists(os.path.join(distorted_folder, technique)):
                    raise Exception(f"Distortion technique {technique} not found in {distorted_folder}")

            folders_to_hash[folder] = distorted_folder

        return folders_to_hash

    def distort_images(self, input_folders):
        # TODO: implement dynamic distortion generation for non-load flows.
        pass

    def get_hash_objects(self):
        """Instantiate the requested hashing methods and attach the selected databases."""
        hash_objects = []
        for technique in self.hashing_techniques:
            hash_objects.append(HASH_METHODS[technique]())
            hash_objects[-1].set_database(self.databases)
        return hash_objects

    def generate_graphs(self):
        """Run every selected analysis method and save the results to a timestamped folder."""
        graph_objects = []
        print(self.folders_to_hash)
        for graph in self.graphs:
            graph_objects.append(RESULT_METHODS[graph](self.hash_objects, self.folders_to_hash, self.cache, self.distortion_techniques))

        result_folder = os.path.join(self.settings["working_directory"], "results", self.run_name)
        os.makedirs(result_folder)

        total = len(graph_objects)
        print("\n" * 6)
        print("------------------TRACKING GRAPH PROGRESS------------------")
        print("\n\n")
        progress_bar = tqdm(total=total)
        for graph in graph_objects:
            progress_bar.set_description(f"Executing {graph.__class__.__name__}")
            graph.execute(result_folder)
            progress_bar.update(1)
        progress_bar.set_description(f"Finished")
        progress_bar.close()

    def generate_report(self):
        """Generate an HTML summary for the experiment execution."""
        pass


# if __name__ == "__main__":
#     parser = argparse.ArgumentParser(description="A framework to test/evaluate different (perceptual)hashing methods")
#
#     parser.add_argument('-m', '--method', type=str, choices=["clip-interrogator", "none"], default="clip-interrogator", help="Method of perceptual hashing to be used")
#     parser.add_argument('-a', '--amount', type=int, default=10, help="Amount of images to be edited for the test")
#     parser.add_argument('-t', '--transformation', type=str, default="none", help="The type of transformation to be applied to the images")
#     parser.add_argument('-f', '--folder', type=str, default="none", help="The folder where images are stored that need to be matched to the original images")
#
#     args = parser.parse_args()
#
#     perception_hash = PerceptionHash(args.method, args.amount, args.transformation, args.folder)
