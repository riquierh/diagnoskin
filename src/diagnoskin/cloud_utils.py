from google.cloud import storage
from google.cloud.storage import transfer_manager

def download_blob(
  bucket_name: str,
  source_blob_name: str,
  destination_file_name: str
):
    """Downloads a blob from the bucket.

    Params:
    - bucket_name: str, name of the GCS bucket
    - source_blob_name: str, name of the blob in the bucket
    - destination_file_name: str, local path to save the downloaded file
    """
    storage_client = storage.Client()
    bucket = storage_client.bucket(bucket_name)

    blob = bucket.blob(source_blob_name)
    blob.download_to_filename(destination_file_name)


def list_top_level(bucket_name: str, prefix: str = ""):
    storage_client = storage.Client()
    bucket = storage_client.bucket(bucket_name)
    blobs = bucket.list_blobs(prefix=prefix, delimiter="/")

    # Iterate through blobs first to populate blobs.prefixes
    files = [blob.name for blob in blobs]
    directories = list(blobs.prefixes)

    print("Files:", files)
    print("Directories:", directories)
    return files,directories

def download_blob_recursive(bucket_name: str = "diagnoskin", prefix: str = "",output_folder: str = ".") :
    storage_client = storage.Client()
    bucket = storage_client.bucket(bucket_name)
    names = [b.name for b in bucket.list_blobs(prefix=prefix) if not b.name.endswith("/")]
    transfer_manager.download_many_to_path(bucket, names, destination_directory=output_folder)

if __name__ == "__main__":
    files,directories = list_top_level("diagnoskin" ,prefix = "raw_data/image_data/dataset_skintype_vit_final/test/dry/")

    #some test in local
    download_blob_recursive(prefix = "raw_data/image_data/dataset_skintype_vit_final/test/dry/",output_folder = "./processed_data" )
