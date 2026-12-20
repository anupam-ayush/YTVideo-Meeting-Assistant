from dotenv import load_dotenv
load_dotenv()

from utils.audio_processor import process_input, cleanup_files
from core.transcriber import transcribe_all
from core.summariser import summarise, generate_title
from core.extractor import extract_action_items, extract_key_decisions, extract_questions
from core.rag_engine import build_rag_chain, load_rag_chain, ask_question
from core.vector_store import list_saved_collections

from langchain_core.messages import HumanMessage, AIMessage


def run_pipeline(source: str, language: str = "english", translate: bool = False) -> dict:
    print("Starting AI video assistant...")

    chunks = process_input(source)
    try:
        transcript = transcribe_all(chunks, language, translate)
        if not transcript.strip():
            raise RuntimeError("Transcription returned empty text. Check the audio source.")
    finally:
        # Delete all chunks
        cleanup_files(chunks)
    
    print(f"Raw transcription:\n{transcript}")

    title = generate_title(transcript)

    summary = summarise(transcript)

    action_item = extract_action_items(transcript)

    decisions = extract_key_decisions(transcript)

    questions = extract_questions(transcript)

    rag_chain = build_rag_chain(transcript, title, summary)

    return {
        "title": title,
        "transcript": transcript,
        "summary": summary,
        "action_items": action_item,
        "key_decisions": decisions,
        "open_questions": questions,
        "rag_chain": rag_chain
    }


if __name__ == "__main__":
    
    print("\n1) Process a new video/audio")
    print("2) Chat with a previously processed meeting")
    choice = input("Choose an option (1/2): ").strip()
    
    rag_chain = None

    if choice == "2":
        saved = list_saved_collections()
        if not saved:
            print("No saved meetings found in vector_db. Please process one first.")
            raise SystemExit(0)

        print("\nSaved Meetings (newest first):")
        for idx, name in enumerate(saved, start=1):
            print(f"  {idx}. {name}")

        pick = input(f"Select meeting (1-{len(saved)}): ").strip()
        if not pick.isdigit() or not (1 <= int(pick) <= len(saved)):
            print("Invalid selection.")
            raise SystemExit(1)

        selected = saved[int(pick) - 1]
        print(f"Loading '{selected}'...")
        rag_chain = load_rag_chain(selected)
    
    else:
    
        #Phase 1- providing new source and getting transcript and building rag
        source = input("Enter YouTube URL or local file path: ").strip()
        language = input("Language of the audio (english/hinglish): ").strip() or "english"
        translate = input("Want to translate to english (y/n): ").strip().lower() in ("y", "yes")

        result = run_pipeline(source, language, translate)

        print("\n" + "=" * 60)
        print(f"Title: {result['title']}")
        print(f"\nSummary:\n{result['summary']}")
        print(f"\nAction Items:\n{result['action_items']}")
        print(f"\nKey Decisions:\n{result['key_decisions']}")
        print(f"\nOpen Questions:\n{result['open_questions']}")
        print("=" * 60)

        rag_chain = result["rag_chain"]



    # Phase 2- Chat with your meeting via RAG
    print("\nChat with your meeting (type 'exit' to quit)\n")
    # rag_chain = result["rag_chain"]
    chat_history=[]
    MAX_TURNS = 5 # keep the last 5 exchanges (10 messages)
    while True:
        question = input("You: ").strip()
        if question.lower() in ["exit", "quit", "q", "0"]:
            print("Goodbye!")
            break
        if not question:
            continue
        # slice an even number of messages so history always starts with HumanMessage
        recent_history = chat_history[-(MAX_TURNS * 2):]
        
        answer = ask_question(rag_chain, question,recent_history)
        print(f"\nAssistant: {answer}\n")

        chat_history.append(HumanMessage(content=question))
        chat_history.append(AIMessage(content=answer))        


##when hinglish is selected give translate as y