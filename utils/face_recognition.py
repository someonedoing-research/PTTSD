import libreface 
video_path = "data\Video\Casestudy_youtube.mp4"
detected_attributes = libreface.get_facial_attributes(video_path,
                                                    #    batch_size = 256,
                                                    #    num_workers = 2,
                                                    # weights_download_dir = "your/directory/path",
                                                    output_save_path = "data\Video.csv"
                                                       )
libreface.get_facial_attributes(image_or_video_path,
                                )
