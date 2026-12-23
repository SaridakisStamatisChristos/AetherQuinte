"""Browser integration check against a served deployment."""
import shutil
import sys
from playwright.sync_api import sync_playwright


def smoke(url):
    with sync_playwright() as driver:
        browser = driver.chromium.launch(executable_path=shutil.which("google-chrome") or shutil.which("chromium"))
        page = browser.new_page()
        errors = []
        page.on("pageerror", lambda exc: errors.append(str(exc)))
        page.goto(url)
        page.wait_for_selector("#metrics tr", timeout=15000)
        for width in (360, 1280):
            page.set_viewport_size(dict(width=width, height=800))
            assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
            if page.locator("#race option").count():
                assert page.locator("#picks b").count() == 5
                page.select_option("#sort", "number")
                nums = [int(x[1:]) for x in page.locator("#rows td:nth-child(2)").all_text_contents()]
                assert sorted(nums) == nums
                print(width, page.locator("#status").inner_text(), len(nums))
            page.select_option("#sample", "all")
            assert page.locator("#metrics tr").count() == 4
            page.select_option("#sample", "quinte")
        assert not errors, errors
        browser.close()


if __name__ == "__main__":
    smoke(sys.argv[1])
