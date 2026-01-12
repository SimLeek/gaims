#!/usr/bin/env python
"""
Simple ROM importer for curiosity-driven RL training.
Creates minimal Stable-Retro integrations with zero reward.

Usage:
    python3 -m curious_import <rom_directory> <output_directory>

Example:
    python3 -m curious_import /home/simleek/rom/snes ./custom_integrations
"""

import json
import os
import sys
import shutil
import hashlib
import zipfile
import tempfile

# ROM extensions mapped to Stable-Retro system names
ROM_EXTENSIONS = {
    '.nes': 'Nes',
    '.sfc': 'Snes',
    '.smc': 'Snes',
    '.md': 'Genesis',
    '.gen': 'Genesis',
    '.gb': 'GameBoy',
    '.gbc': 'GameBoy',
    '.gba': 'GbAdvance',
    '.a26': 'Atari2600',
    '.gg': 'GameGear',
    '.sms': 'MasterSystem',
    '.pce': 'TurboGrafx16',
    '.n64': "N64",
    '.v64': "N64",
    '.z64': "N64",
    '.bin': "N64",
    '.u1': "N64",
    '.ndd': "N64",
}


def get_rom_hash(filepath):
    """Compute SHA-1 hash of ROM file."""
    sha1 = hashlib.sha1()
    with open(filepath, 'rb') as f:
        sha1.update(f.read())
    return sha1.hexdigest()


def sanitize_name(filename):
    """Convert filename to valid game name."""
    # Remove extension
    name = os.path.splitext(filename)[0]
    # Replace problematic characters
    name = name.replace(' ', '_').replace('(', '').replace(')', '')
    name = ''.join(c for c in name if c.isalnum() or c in '_-')
    return name


def create_minimal_integration(rom_path, output_dir):
    """
    Create a minimal Stable-Retro integration with zero reward.

    Args:
        rom_path: Path to the ROM file
        output_dir: Base directory for custom integrations

    Returns:
        Name of created integration or None if unsupported
    """
    filename = os.path.basename(rom_path)
    ext = os.path.splitext(filename)[1].lower()

    if ext not in ROM_EXTENSIONS:
        print(f"Skipping unsupported file: {filename}")
        return None

    system = ROM_EXTENSIONS[ext]
    game_name = sanitize_name(filename)
    integration_name = f"{game_name}-{system}"

    integration_dir = os.path.join(output_dir, integration_name)
    os.makedirs(integration_dir, exist_ok=True)

    # Copy ROM with standard name
    rom_dest = os.path.join(integration_dir, f"rom{ext}")
    shutil.copy2(rom_path, rom_dest)

    # Create metadata.json
    metadata = {
        "name": game_name,
        "system": system,
        "default_state": None,
        "original_rom_name": filename
    }
    with open(os.path.join(integration_dir, "metadata.json"), "w") as f:
        json.dump(metadata, f, indent=2)

    # Create data.json (empty variables - no RAM tracking)
    data = {
        "info": {}
    }
    with open(os.path.join(integration_dir, "data.json"), "w") as f:
        json.dump(data, f, indent=2)

    # Create scenario.json (zero reward, never done)
    scenario = {
        "reward": 0,
        "done": False
    }
    with open(os.path.join(integration_dir, "scenario.json"), "w") as f:
        json.dump(scenario, f, indent=2)

    # Create rom.sha for reference
    rom_hash = get_rom_hash(rom_path)
    with open(os.path.join(integration_dir, "rom.sha"), "w") as f:
        f.write(rom_hash)

    return integration_name


def process_zip_file(zip_path, output_dir):
    """
    Extract and process ROMs from a zip file.

    Args:
        zip_path: Path to the zip file
        output_dir: Base directory for custom integrations

    Returns:
        Number of ROMs imported from this zip
    """
    imported = 0

    try:
        with zipfile.ZipFile(zip_path, 'r') as zf:
            with tempfile.TemporaryDirectory() as tmpdir:
                # Extract all files to temp directory
                zf.extractall(tmpdir)

                # Process extracted files
                for root, dirs, files in os.walk(tmpdir):
                    for filename in files:
                        filepath = os.path.join(root, filename)
                        ext = os.path.splitext(filename)[1].lower()

                        if ext in ROM_EXTENSIONS:
                            print(f"  Found in zip: {filename}")
                            integration_name = create_minimal_integration(filepath, output_dir)
                            if integration_name:
                                imported += 1
                                print(f"    → Created: {integration_name}")
    except zipfile.BadZipFile:
        print(f"  Warning: Invalid zip file: {zip_path}")
    except Exception as e:
        print(f"  Warning: Error processing zip {zip_path}: {e}")

    return imported


def main():
    if len(sys.argv) != 3:
        print("Usage: python3 -m curious_import <rom_directory> <output_directory>")
        print("\nExample:")
        print("  python3 -m curious_import /home/simleek/rom/snes ./custom_integrations")
        sys.exit(1)

    rom_dir = sys.argv[1]
    output_dir = sys.argv[2]

    if not os.path.isdir(rom_dir):
        print(f"Error: ROM directory does not exist: {rom_dir}")
        sys.exit(1)

    os.makedirs(output_dir, exist_ok=True)

    imported_count = 0

    print(f"Scanning for ROMs in: {rom_dir}")
    print(f"Output directory: {output_dir}")
    print()

    for root, dirs, files in os.walk(rom_dir):
        for filename in files:
            filepath = os.path.join(root, filename)
            ext = os.path.splitext(filename)[1].lower()

            if ext=='.zip':
                imported_count += process_zip_file(filepath, output_dir)

            if ext in ROM_EXTENSIONS:
                print(f"Importing: {filename}")
                integration_name = create_minimal_integration(filepath, output_dir)
                if integration_name:
                    imported_count += 1
                    print(f"  → Created: {integration_name}")

    print()
    print(f"Imported {imported_count} game(s)")
    print()
    print("To use in your code:")
    print(f"  import stable_retro as retro")
    print(f"  retro.data.Integrations.add_custom_path('{os.path.abspath(output_dir)}')")
    print(f"  games = retro.data.list_games(retro.data.Integrations.ALL)")


if __name__ == "__main__":
    main()