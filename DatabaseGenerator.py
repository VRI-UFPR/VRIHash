"""Generate reference databases for every hash method in the project.

This script is a convenience wrapper around the hash methods in the project. It
validates an input directory, normalizes the file names to the expected pattern,
and creates one database folder per hashing method.
"""

from hash_methods import HASH_METHODS
from Utilities import rename_images_in_input_folder
import argparse
import json
import os


class DatabaseGenerator():
    """Create a reference hash database for each configured hashing technique."""

    def __init__(self, input_dir, input_dirname, workdir):
        self.input_dir = input_dir
        self.input_dirname = input_dirname
        self.workdir = workdir
        self.hash_objects = []

        self.execute()

    def execute(self):
        print("------Executing DatabaseGenerator------")
        print("Input directory name: " + self.input_dirname)
        self.generate_hash_objects()
        self.check_required_variables()
        self.generate_databases()

    def generate_hash_objects(self):
        """Instantiate one hash object for each registered method."""
        for value in HASH_METHODS.values():
            self.hash_objects.append(value())

    def check_required_variables(self):
        """Validate the input folder and ensure the destination structure exists."""
        # The source images must exist and contain at least one entry.
        if not os.path.exists(self.input_dir):
            raise Exception("Input directory does not exist")
        if len(os.listdir(self.input_dir)) == 0:
            raise Exception("Input directory is empty")

        # Some hash pipelines assume a standardized naming scheme for image files.
        rename_images_in_input_folder(self.input_dir, self.input_dirname)

        # Store database outputs under the project workspace, grouped by input folder.
        self.database_path = os.path.join(self.workdir, "databases", self.input_dirname)
        if not os.path.exists(self.database_path):
            os.makedirs(self.database_path)

    def generate_databases(self):
        """Create one database directory per hashing method if it does not already exist."""
        print("---Generating databases---")
        for hash_object in self.hash_objects:
            print("Generating database for " + hash_object.__class__.__name__)
            current_db_folder = os.path.join(self.database_path, hash_object.__class__.__name__)
            # Skip regeneration unless the user manually deletes the folder.
            if os.path.exists(current_db_folder):
                print(f"Database folder for {hash_object.__class__.__name__} already exists, delete it if you want to regenerate the database.")
                print(current_db_folder)
            else:
                os.mkdir(current_db_folder)
                hash_object.database_generation(self.input_dir, current_db_folder)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="A framework to generate a hash database of a specific input folder.")
    # Read the project settings so the CLI accepts only known input datasets.
    with open("Settings.json") as file:
        settings = json.load(file)

    parser.add_argument('-i', '--input', type=str, choices=settings["input_directories"].keys(), help="The folder containing the original images, you can add input folders in Settings.json")

    args = parser.parse_args()

    # Require the input dataset to be selected explicitly.
    if args.input is None:
        parser.error("You need to select an input folder with the -i option. Use -h for help.")

    databaseGenerator = DatabaseGenerator(settings["input_directories"][args.input], args.input, settings["working_directory"])
