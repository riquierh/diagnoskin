run_api:
	uv run uvicorn api.fast:app --reload

docker_build_local:
	docker build -t diagnoskin-api:dev .

docker_run_local:
	docker run -p 8001:8080 diagnoskin-api:dev

docker_build_gcpimage:
	docker build --platform linux/amd64 -t ${GAR_IMAGE_NAME}:prod .

docker_run_gcpimage:
	docker run -p 8001:8080 ${GAR_IMAGE_NAME}:prod

docker_push:
	docker push ${GAR_IMAGE_NAME}:prod

docker_deploy:
	gcloud run deploy \
  --image ${GAR_IMAGE_NAME}:prod \
  --region ${GCP_REGION} \
	--memory 4Gi

train_vgg:
	nohup uv run python -m diagnoskin.images.model_flow vgg 224

train_vgg_big:
	nohup uv run python -m diagnoskin.images.model_flow vgg 512

train_vgg_dropout:
	nohup uv run python -m diagnoskin.images.model_flow vgg_dropout 224

train_big_cnn:
	nohup uv run python -m diagnoskin.images.model_flow big_cnn 224

train_cnn_aug:
	nohup uv run python -m diagnoskin.images.model_flow cnn_aug 224

train_resnet:
	nohup uv run python -m diagnoskin.images.model_flow resnet 224

train_resnet_crop_aug:
	nohup uv run python -m diagnoskin.images.model_flow resnet_crop_aug 224

train_resnet_crop:
	nohup uv run python -m diagnoskin.images.model_flow resnet_crop 224

train_models_on_vm: train_cnn_aug train_vgg_dropout
