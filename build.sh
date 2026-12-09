#!/usr/bin/env bash
set -o errexit

pip install --upgrade pip
pip install -r requirements.txt
pip install facenet-pytorch --no-deps

python manage.py collectstatic --no-input
python manage.py migrate
