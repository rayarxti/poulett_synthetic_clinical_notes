import sys
from pathlib import Path
project_root = Path(__file__).resolve().parent
sys.path.append(str(project_root))
project_root = project_root.parent
sys.path.insert(0, str(project_root))

from src.data_generator import generate_patients, generate_admissions, generate_journeys, generate_clinical_notes, add_augmentations, save_final_outputs
from datetime import datetime
from config.params import PARAMS
import asyncio

# INSERT RUN NAME BELOW
# This will be saved in the journey dataset at the end of the notebook for evaluation purposes
run_name = "trial"
current_time = datetime.now()
version_tag = current_time.strftime("%Y-%m-%d") + f"/{run_name}"
print(f"Run name: {run_name}\nDate: {current_time}\nVersion tag: {version_tag}")

async def patient_cell():
    patient_generator = generate_patients()
    patients = await patient_generator.run(return_output = True)
    patient_generator.write_patients_to_dataset()

async def admission_cell():
    admission_generator = generate_admissions()
    admissions = await admission_generator.run(return_output = True)
    admission_generator.write_admissions_to_dataset()

async def journey_cell():
    journey_generator = generate_journeys()
    journeys = await journey_generator.run(return_outputs = True)
    journey_generator.write_journeys_to_dataset()

async def clinical_notes_cell():
    clinical_note_generator = generate_clinical_notes()
    notes = await clinical_note_generator.run(return_output = True)
    clinical_note_generator.write_patient_documents_to_dataset()

async def augmentation_cell():
    augmentator = add_augmentations()
    augmented_notes = await augmentator.run(True)
    augmentator.write_final_documents_to_dataset()

def output_cell():
    output_saver = save_final_outputs()
    patient_jsonl_path = output_saver.run(run_name, current_time, version_tag)
    print(f"Exported patient records to {patient_jsonl_path}")

async def main():
    # await patient_cell()
    # await admission_cell()
    # await journey_cell()
    await clinical_notes_cell()
    await augmentation_cell()
    output_cell()


if __name__ == "__main__":
    asyncio.run(main())