# test_playwright.py
from playwright.sync_api import sync_playwright

def main():
    with sync_playwright() as p:
        # Launch Chromium browser
        browser = p.chromium.launch(headless=False)  # Set to True if you don't want to see the browser
        page = browser.new_page()
        
        # Navigate to a website
        page.goto("https://playwright.dev")
        
        # Print the page title
        print(f"Page title: {page.title()}")
        
        # Take a screenshot
        page.screenshot(path="screenshot.png")
        print("Screenshot saved as screenshot.png")
        
        # Close the browser
        browser.close()

if __name__ == "__main__":
    main()