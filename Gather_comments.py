
from datetime import date
import os
import pandas as pd
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError

# Configuration
API_KEY = os.environ.get("YOUTUBE_API_KEY", "AIzaSyDPzMSkUQb6iexof7V4_MOuWjjAwn7HPyk")
EBC_CHANNEL_ID = "UCOhrz3uRCOHmK6ueUstw7_Q"
VIDEO_IDS = [
    "CVd6OO_fLOI",  # PM Abiy Ahmed - Red Sea | https://www.youtube.com/watch?v=CVd6OO_fLOI
    "1T0vZzCE3K4",  # Birtu Weg - Prof. Berhanu Nega | https://www.youtube.com/watch?v=1T0vZzCE3K4
    "H8eh1rlzMZk",  # Getachew Reda Interview | https://www.youtube.com/watch?v=H8eh1rlzMZk
    "DvYihbEnRhI",  # Field Marshal Berhanu Jula Parliament Q&A | https://www.youtube.com/watch?v=DvYihbEnRhI
    "ndwxMqtH23s",  # PM Abiy Ahmed Statement | https://www.youtube.com/watch?v=ndwxMqtH23s
    "uLYYJhH_mR4",  # PM Abiy Ahmed Special Interview | https://www.youtube.com/watch?v=uLYYJhH_mR4
    "DVFhZjlaYQo",  # PM Abiy Ahmed Interview Part 1 | https://www.youtube.com/watch?v=DVFhZjlaYQo
    "VQOfAfdbs2A",  # PM Abiy Ahmed Medemer Interview | https://www.youtube.com/watch?v=VQOfAfdbs2A
    "WPeRJdeWPg8",  # PM Abiy Ahmed Amhara Interview Part 1 | https://www.youtube.com/watch?v=WPeRJdeWPg8
    "8ejP6Qb9EFU",  # Nebiyu Sihulmikael Interview | https://www.youtube.com/watch?v=8ejP6Qb9EFU
    "lL6slw65cuQ",  # ETV Erob Tigray Visit | https://www.youtube.com/watch?v=lL6slw65cuQ
    "RA1d8D12jXQ",  # EBC Gashena Front Report | https://www.youtube.com/watch?v=RA1d8D12jXQ
    "18GuTjwGByM",  # ETV Military Attaches Briefing | https://www.youtube.com/watch?v=18GuTjwGByM
    "XsPNIQeMY4g",  # ETV East Wollega Operation | https://www.youtube.com/watch?v=XsPNIQeMY4g
    "FHU0hoPYbT0",  # ETV Kemisse Liberation Statement | https://www.youtube.com/watch?v=FHU0hoPYbT0
    "r8H4wo5xNzo",  # ETV Tigray Interim Administration | https://www.youtube.com/watch?v=r8H4wo5xNzo
    "53epRaC_1jY",  # ETV Arms Plane Briefing | https://www.youtube.com/watch?v=53epRaC_1jY
]
VIDEO_INFO = {
    "CVd6OO_fLOI": "EBC | PM Abiy Ahmed - Red Sea Interview",
    "1T0vZzCE3K4": "EBC | Birtu Weg - Prof. Berhanu Nega Interview",
    "H8eh1rlzMZk": "EBC | Getachew Reda Political Interview",
    "DvYihbEnRhI": "EBC | Field Marshal Berhanu Jula Parliament Q&A",
    "ndwxMqtH23s": "EBC | PM Abiy Ahmed Current Affairs Statement",
    "uLYYJhH_mR4": "EBC | PM Abiy Ahmed Special Interview",
    "DVFhZjlaYQo": "EBC | PM Abiy Ahmed Interview (Part 1)",
    "VQOfAfdbs2A": "EBC | PM Abiy Ahmed Medemer Interview",
    "WPeRJdeWPg8": "EBC | PM Abiy Ahmed Amhara Region Interview (Part 1)",
    "8ejP6Qb9EFU": "EBC | Nebiyu Sihulmikael Political Interview",
    "lL6slw65cuQ": "EBC | Erob Tigray Visit Report",
    "RA1d8D12jXQ": "EBC | Gashena Front Report",
    "18GuTjwGByM": "EBC | Military Attaches Briefing",
    "XsPNIQeMY4g": "EBC | East Wollega Operation Report",
    "FHU0hoPYbT0": "EBC | Kemisse Liberation Statement",
    "r8H4wo5xNzo": "EBC | Tigray Interim Administration Report",
    "53epRaC_1jY": "EBC | Arms Plane Briefing",
}
MAX_COMMENTS_PER_VIDEO = 450
OUTPUT_PATH = "data/ebc_comments_raw_unnormalized.csv"


def collect_video_comments(youtube, video_id, max_comments):
    """Collect up to max_comments top-level comments for a single YouTube video."""
    comments = []
    next_page_token = None

    while len(comments) < max_comments:
        request = youtube.commentThreads().list(
            part="snippet",
            videoId=video_id,
            maxResults=100,
            textFormat="plainText",
            order="relevance",
            pageToken=next_page_token,
        )
        response = request.execute()

        for item in response.get("items", []):
            top_comment = item["snippet"]["topLevelComment"]
            snippet = top_comment["snippet"]
            comments.append({
                "comment_id": top_comment["id"],
                "comment": snippet["textDisplay"],
                "video_id": video_id,
                "video_url": f"https://www.youtube.com/watch?v={video_id}",
                "published_at": snippet["publishedAt"],
                "collection_date": date.today().isoformat(),
                "source_video_info": VIDEO_INFO.get(video_id, "EBC Official YouTube Video"),
                "label": "",
            })
            if len(comments) >= max_comments:
                break

        next_page_token = response.get("nextPageToken")
        if not next_page_token:
            break

    return comments


def collect_comments():
    """Collect comments across EBC political interview videos and save to CSV."""
    if not API_KEY:
        raise ValueError("YOUTUBE_API_KEY environment variable is missing.")

    youtube = build("youtube", "v3", developerKey=API_KEY)
    all_comments = []

    for video_id in VIDEO_IDS:
        video_comments = collect_video_comments(youtube, video_id, MAX_COMMENTS_PER_VIDEO)
        all_comments.extend(video_comments)
        print(f"Collected {len(video_comments)} comments from {video_id}")

    df = pd.DataFrame(all_comments)
    df.drop_duplicates(subset=["comment_id"], inplace=True)
    df.reset_index(drop=True, inplace=True)
    df.insert(0, "id", [f"{i:04d}" for i in range(1, len(df) + 1)])

    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    df.to_csv(OUTPUT_PATH, index=False, encoding="utf-8-sig")

    print("Collection completed!")
    print("Total comments collected:", len(df))
    print("Saved to:", OUTPUT_PATH)


if __name__ == "__main__":
    try:
        collect_comments()
    except HttpError as error:
        print("YouTube API error:", error)
    except Exception as error:
        print("Error:", error)
