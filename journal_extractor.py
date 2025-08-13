#!/usr/bin/env python3
"""
Simple Academic Journal Data Extractor
Easy-to-use script for extracting TESOL Quarterly articles
Requires only basic Python libraries
"""

import requests
import pandas as pd
import time
import re
from datetime import datetime
import json
import os

class SimpleJournalExtractor:
    def __init__(self, excel_file="Linguistics Journal Scoping Review.xlsx"):
        self.excel_file = excel_file
        self.session = requests.Session()
        self.session.headers.update({
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
        })
        
    def extract_crossref_tesol(self, year_start=2015, year_end=2025):
        """Extract TESOL Quarterly articles using Crossref API."""
        print(f"Extracting TESOL Quarterly articles from {year_start}-{year_end}...")
        
        articles = []
        offset = 0
        rows = 100
        
        while True:
            url = "https://api.crossref.org/works"
            params = {
                'filter': f'issn:1545-7249,from-pub-date:{year_start},until-pub-date:{year_end}',
                'rows': rows,
                'offset': offset,
                'select': 'title,author,published-print,published-online,container-title,volume,issue,abstract'
            }
            
            try:
                print(f"Fetching articles {offset + 1} to {offset + rows}...")
                response = self.session.get(url, params=params, timeout=30)
                response.raise_for_status()
                data = response.json()
                
                items = data['message']['items']
                if not items:
                    break
                
                for item in items:
                    article = self._parse_crossref_article(item)
                    if article:
                        articles.append(article)
                        print(f"  ✓ {article['Title'][:60]}...")
                
                if len(items) < rows:
                    break
                    
                offset += rows
                time.sleep(1)  # Be nice to the API
                
            except Exception as e:
                print(f"Error fetching data: {e}")
                break
        
        print(f"Found {len(articles)} articles")
        return articles
    
    def _parse_crossref_article(self, item):
        """Parse article data from Crossref API response."""
        try:
            # Title
            title = item.get('title', [''])[0] if item.get('title') else ''
            
            # Authors
            authors = []
            for author in item.get('author', []):
                given = author.get('given', '')
                family = author.get('family', '')
                full_name = f"{given} {family}".strip()
                if full_name:
                    authors.append(full_name)
            authors_str = ", ".join(authors)
            
            # Publication year
            year = ''
            if 'published-print' in item and item['published-print'].get('date-parts'):
                year = str(item['published-print']['date-parts'][0][0])
            elif 'published-online' in item and item['published-online'].get('date-parts'):
                year = str(item['published-online']['date-parts'][0][0])
            
            # Journal info
            journal_base = "TESOL Quarterly"
            volume = item.get('volume', '')
            issue = item.get('issue', '')
            
            if volume and issue:
                journal_name = f"{journal_base} (Volume {volume}, Issue {issue})"
            elif volume:
                journal_name = f"{journal_base} (Volume {volume})"
            else:
                journal_name = journal_base
            
            # Abstract (clean HTML if present)
            abstract = item.get('abstract', '')
            if abstract:
                # Simple HTML tag removal
                abstract = re.sub(r'<[^>]+>', '', abstract)
                abstract = re.sub(r'\s+', ' ', abstract).strip()
            
            return {
                'Journal': journal_name,
                'Publication Year': year,
                'Author(s)': authors_str,
                'Title': title,
                'Keywords': '',  # Not typically available in Crossref
                'Abstracts': abstract
            }
            
        except Exception as e:
            print(f"Error parsing article: {e}")
            return None
    
    def extract_pubmed_search(self, search_term="TESOL Quarterly", year_start=2015, year_end=2025):
        """Extract articles from PubMed (if available)."""
        print(f"Searching PubMed for '{search_term}'...")
        
        base_url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/"
        articles = []
        
        try:
            # Search for article IDs
            search_url = f"{base_url}esearch.fcgi"
            search_params = {
                'db': 'pubmed',
                'term': f'"{search_term}"[Journal] AND {year_start}:{year_end}[PDAT]',
                'retmax': 1000,
                'retmode': 'json'
            }
            
            response = self.session.get(search_url, params=search_params, timeout=30)
            response.raise_for_status()
            search_data = response.json()
            
            id_list = search_data.get('esearchresult', {}).get('idlist', [])
            
            if not id_list:
                print("No articles found in PubMed")
                return articles
            
            print(f"Found {len(id_list)} articles in PubMed")
            
            # Fetch article details in batches
            batch_size = 20
            for i in range(0, len(id_list), batch_size):
                batch_ids = id_list[i:i + batch_size]
                ids_str = ','.join(batch_ids)
                
                fetch_url = f"{base_url}efetch.fcgi"
                fetch_params = {
                    'db': 'pubmed',
                    'id': ids_str,
                    'retmode': 'xml'
                }
                
                try:
                    response = self.session.get(fetch_url, params=fetch_params, timeout=30)
                    response.raise_for_status()
                    
                    # Parse XML response (basic parsing)
                    xml_content = response.text
                    batch_articles = self._parse_pubmed_xml(xml_content)
                    articles.extend(batch_articles)
                    
                    time.sleep(0.5)  # Rate limiting
                    
                except Exception as e:
                    print(f"Error fetching batch {i//batch_size + 1}: {e}")
                    continue
                    
        except Exception as e:
            print(f"Error with PubMed search: {e}")
            
        return articles
    
    def _parse_pubmed_xml(self, xml_content):
        """Basic XML parsing for PubMed articles."""
        articles = []
        # This is a simplified parser - for production use, consider using xml.etree.ElementTree
        
        # Extract articles using regex (basic approach)
        article_patterns = re.findall(r'<PubmedArticle>(.*?)</PubmedArticle>', xml_content, re.DOTALL)
        
        for article_xml in article_patterns:
            try:
                # Extract title
                title_match = re.search(r'<ArticleTitle>(.*?)</ArticleTitle>', article_xml, re.DOTALL)
                title = title_match.group(1) if title_match else ''
                title = re.sub(r'<[^>]+>', '', title).strip()
                
                # Extract authors
                author_pattern = r'<Author.*?><LastName>(.*?)</LastName>(?:<ForeName>(.*?)</ForeName>)?.*?</Author>'
                author_matches = re.findall(author_pattern, article_xml, re.DOTALL)
                authors = []
                for last, first in author_matches:
                    full_name = f"{first} {last}".strip() if first else last
                    authors.append(full_name)
                authors_str = ", ".join(authors)
                
                # Extract year
                year_match = re.search(r'<PubDate>.*?<Year>(\d{4})</Year>', article_xml, re.DOTALL)
                year = year_match.group(1) if year_match else ''
                
                # Extract abstract
                abstract_match = re.search(r'<Abstract>.*?<AbstractText.*?>(.*?)</AbstractText>.*?</Abstract>', 
                                         article_xml, re.DOTALL)
                abstract = abstract_match.group(1) if abstract_match else ''
                abstract = re.sub(r'<[^>]+>', '', abstract).strip()
                
                # Extract journal
                journal_match = re.search(r'<Title>(.*?)</Title>', article_xml, re.DOTALL)
                journal = journal_match.group(1) if journal_match else 'TESOL Quarterly'
                
                if title:  # Only add if we have a title
                    articles.append({
                        'Journal': journal,
                        'Publication Year': year,
                        'Author(s)': authors_str,
                        'Title': title,
                        'Keywords': '',
                        'Abstracts': abstract
                    })
                    
            except Exception as e:
                print(f"Error parsing PubMed article: {e}")
                continue
                
        return articles
    
    def save_to_excel(self, articles, append=True):
        """Save articles to Excel file matching your format."""
        print(f"Saving {len(articles)} articles to {self.excel_file}...")
        
        # Create DataFrame with exact column structure
        df = pd.DataFrame(articles, columns=[
            'Journal', 'Publication Year', 'Author(s)', 
            'Title', 'Keywords', 'Abstracts'
        ])
        
        try:
            if append and os.path.exists(self.excel_file):
                # Read existing data
                existing_df = pd.read_excel(self.excel_file, sheet_name=0)
                
                # Combine with new data
                combined_df = pd.concat([existing_df, df], ignore_index=True)
                
                # Remove duplicates based on title
                combined_df = combined_df.drop_duplicates(subset=['Title'], keep='first')
                
                # Save back to Excel
                combined_df.to_excel(self.excel_file, index=False, sheet_name='工作表1')
                print(f"Appended data to existing file. Total rows: {len(combined_df)}")
                
            else:
                # Create new file
                df.to_excel(self.excel_file, index=False, sheet_name='工作表1')
                print(f"Created new file with {len(df)} articles")
                
        except Exception as e:
            print(f"Error saving to Excel: {e}")
            # Fallback: save as CSV
            csv_file = self.excel_file.replace('.xlsx', '.csv')
            df.to_csv(csv_file, index=False)
            print(f"Saved as CSV instead: {csv_file}")
    
    def run_extraction(self, year_start=2015, year_end=2025, sources=['crossref']):
        """Run the complete extraction process."""
        print("=" * 60)
        print("TESOL QUARTERLY DATA EXTRACTOR")
        print("=" * 60)
        print(f"Target file: {self.excel_file}")
        print(f"Year range: {year_start}-{year_end}")
        print(f"Sources: {', '.join(sources)}")
        print()
        
        all_articles = []
        
        # Extract from different sources
        if 'crossref' in sources:
            crossref_articles = self.extract_crossref_tesol(year_start, year_end)
            all_articles.extend(crossref_articles)
            print(f"Crossref: {len(crossref_articles)} articles")
        
        if 'pubmed' in sources:
            pubmed_articles = self.extract_pubmed_search(year_start=year_start, year_end=year_end)
            all_articles.extend(pubmed_articles)
            print(f"PubMed: {len(pubmed_articles)} articles")
        
        # Remove duplicates
        unique_articles = []
        seen_titles = set()
        
        for article in all_articles:
            title_key = article.get('Title', '').lower().strip()
            if title_key and title_key not in seen_titles:
                seen_titles.add(title_key)
                unique_articles.append(article)
        
        print(f"\nTotal unique articles: {len(unique_articles)}")
        
        # Save to Excel
        if unique_articles:
            self.save_to_excel(unique_articles)
            print("✓ Data extraction completed successfully!")
            
            # Show sample
            print(f"\nSample article:")
            sample = unique_articles[0]
            print(f"Title: {sample['Title']}")
            print(f"Authors: {sample['Author(s)']}")
            print(f"Year: {sample['Publication Year']}")
            print(f"Journal: {sample['Journal']}")
            
        else:
            print("No articles found.")
        
        return unique_articles

def main():
    """Main execution function."""
    # Configuration - Edit these settings
    EXCEL_FILE = "Linguistics Journal Scoping Review.xlsx"
    YEAR_START = 2015
    YEAR_END = 2025
    SOURCES = ['crossref']  # Available: 'crossref', 'pubmed'
    
    # Create extractor
    extractor = SimpleJournalExtractor(EXCEL_FILE)
    
    # Run extraction
    try:
        articles = extractor.run_extraction(
            year_start=YEAR_START,
            year_end=YEAR_END,
            sources=SOURCES
        )
        
        print(f"\n🎉 Extraction complete! Found {len(articles)} articles.")
        print(f"📄 Saved to: {EXCEL_FILE}")
        
    except KeyboardInterrupt:
        print("\n⚠️  Extraction cancelled by user")
    except Exception as e:
        print(f"\n❌ Error: {e}")

if __name__ == "__main__":
    main()

# Installation instructions:
"""
SETUP INSTRUCTIONS:

1. Install required packages:
   pip install requests pandas openpyxl

2. Save this script as 'journal_extractor.py'

3. Place your 'Linguistics Journal Scoping Review.xlsx' file in the same folder

4. Run the script:
   python journal_extractor.py

5. The script will:
   - Extract articles from TESOL Quarterly (2015-2025)
   - Append new data to your existing Excel file
   - Remove duplicates automatically
   - Show progress during extraction

CUSTOMIZATION:
- Change YEAR_START/YEAR_END for different date ranges
- Modify SOURCES to include 'pubmed' for additional coverage
- Edit the search terms in extract_pubmed_search() for other journals

The script respects API rate limits and will take a few minutes to complete.
"""