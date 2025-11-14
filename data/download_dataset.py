"""
RAVDESS Dataset Downloader
Downloads and extracts the RAVDESS dataset from Zenodo
"""

import os
import zipfile
import requests
from tqdm import tqdm
from pathlib import Path

# RAVDESS dataset URLs (all 24 actors)
RAVDESS_URLS = [
    "https://zenodo.org/record/1188976/files/Audio_Speech_Actors_01-24.zip"
]

def download_file(url, destination):
    """Download file with progress bar"""
    response = requests.get(url, stream=True)
    total_size = int(response.headers.get('content-length', 0))
    
    with open(destination, 'wb') as file, tqdm(
        desc=destination.name,
        total=total_size,
        unit='iB',
        unit_scale=True,
        unit_divisor=1024,
    ) as progress_bar:
        for data in response.iter_content(chunk_size=1024):
            size = file.write(data)
            progress_bar.update(size)

def extract_zip(zip_path, extract_to):
    """Extract zip file"""
    print(f"Extracting {zip_path.name}...")
    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        zip_ref.extractall(extract_to)
    print(f"Extracted to {extract_to}")

def main():
    # Create data directory
    data_dir = Path(__file__).parent
    ravdess_dir = data_dir / "ravdess"
    ravdess_dir.mkdir(exist_ok=True)
    
    print("=" * 60)
    print("RAVDESS Dataset Downloader")
    print("=" * 60)
    
    for url in RAVDESS_URLS:
        filename = url.split('/')[-1]
        zip_path = ravdess_dir / filename
        
        # Download if not exists
        if not zip_path.exists():
            print(f"\nDownloading {filename}...")
            download_file(url, zip_path)
        else:
            print(f"\n{filename} already exists, skipping download")
        
        # Extract
        extract_zip(zip_path, ravdess_dir)
        
        # Clean up zip file
        print(f"Removing {filename}...")
        zip_path.unlink()
    
    # Verify dataset
    audio_files = list(ravdess_dir.rglob("*.wav"))
    print("\n" + "=" * 60)
    print(f"✓ Dataset downloaded successfully!")
    print(f"✓ Total audio files: {len(audio_files)}")
    print(f"✓ Location: {ravdess_dir.absolute()}")
    print("=" * 60)
    
    # Show sample file structure
    if audio_files:
        print("\nSample files:")
        for file in audio_files[:5]:
            print(f"  - {file.name}")

if __name__ == "__main__":
    main()
