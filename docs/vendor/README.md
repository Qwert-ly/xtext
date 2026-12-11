# html-to-image local patch

`html-to-image.min.js` preserves the source element's computed `font-size`
without rounding or subtracting `0.1px`. Keep this patch when updating the
vendor bundle.

The original adjustment turns `13.5px` into `12.9px` while copying the source
paragraph's fixed height. Long annotations then wrap onto fewer lines and
leave excess space before the next paragraph, as in the `盾` (`mlunq`) entry.
