from langchain.tools import tool
import wikipedia
 
@tool
def search_wikipedia(query: str) -> str:
    """ search information from wikipedia """
    try:
        return wikipedia.summary(query, sentences=3)  
    except:
        return "no wikipedia result"